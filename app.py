"""Book Reader – Edge TTS backend (online, low-latency, no local model)."""
import io, re, os, sys, json, asyncio, warnings, base64, uuid
warnings.filterwarnings('ignore')

from flask import Flask, request, jsonify, send_file, Response
import edge_tts
import requests as _http

app = Flask(__name__)


# ─── OCI Grok 4.7 (单词解释用，和合成/朗读无关) ─────────────────────────────────
# 支持本地文件 + 云端环境变量双模式（和 helth/pdf_reader_demo 同一套模式）：
# 本地开发读已有的 ~/.oci/config；Render 部署时从环境变量动态写出配置+私钥文件。
# 任何一步失败都不让整个 app 崩掉——解释功能本来就是可选项，其它朗读功能不依赖它。

def _load_oci_cfg():
    oci_dir  = os.path.expanduser('~/.oci')
    cfg_path = os.path.join(oci_dir, 'config')
    key_path = os.path.join(oci_dir, 'oci_api_key.pem')

    if os.environ.get('OCI_TENANCY'):
        key_content = os.environ.get('OCI_PRIVATE_KEY', '').strip()
        if not key_content:
            raise RuntimeError('OCI_PRIVATE_KEY env var is empty')
        if not key_content.startswith('-----'):
            key_content = base64.b64decode(key_content).decode('utf-8')
        key_content = key_content.replace('\r\n', '\n').replace('\r', '\n')

        os.makedirs(oci_dir, exist_ok=True)
        with open(key_path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(key_content)
        os.chmod(key_path, 0o600)

        user        = os.environ['OCI_USER']
        fingerprint = os.environ['OCI_FINGERPRINT']
        tenancy     = os.environ['OCI_TENANCY']
        region      = os.environ.get('OCI_REGION', 'us-chicago-1')
        with open(cfg_path, 'w', encoding='utf-8') as f:
            f.write(f'[DEFAULT]\nuser={user}\nfingerprint={fingerprint}\n'
                    f'tenancy={tenancy}\nregion={region}\nkey_file={key_path}\n')

    if not os.path.exists(cfg_path):
        raise RuntimeError('OCI credentials not found (local ~/.oci/config or cloud env vars)')

    import oci as _oci
    return _oci.config.from_file(cfg_path, 'DEFAULT')


try:
    _OCI_CFG = _load_oci_cfg()
except Exception as _e:
    _OCI_CFG = None
    print(f'[book-reader] OCI not configured, /explain will be unavailable: {_e}')

_GROK_MODEL = os.environ.get('GROK_MODEL', 'xai.grok-4.7')
# xai.grok-4.7 不接受 reasoning_effort="none"（实测400："This model does not
# support `reasoning_effort` value `none`."），MINIMAL 是能用的最低档。
_EXPLAIN_REASONING_EFFORT = os.environ.get('EXPLAIN_REASONING_EFFORT', 'MINIMAL')


def _call_oci_explain(word: str, context: str, lang: str) -> str:
    import oci.generative_ai_inference
    import oci.generative_ai_inference.models as M

    # 不信任 ~/.oci/config 里的 region 字段——xai.grok-4.7 的 on-demand serving
    # 目前只在 us-chicago-1，config 文件默认region可能是别的（如ap-singapore-2），
    # 踩过的坑见 pdf_reader_demo / fitness_coach 同类项目。
    region = os.environ.get('OCI_REGION', 'us-chicago-1')
    client = oci.generative_ai_inference.GenerativeAiInferenceClient(
        config=_OCI_CFG,
        service_endpoint=f'https://inference.generativeai.{region}.oci.oraclecloud.com',
    )
    prompt = (
        f'你是贴心的读书词典助手。读者正在读一段文字，长按了其中的「{word}」，'
        f'请直接给出简短解释，不要寒暄、不要重复问题、不要加「解释：」这类前缀。\n'
        f'要求：\n'
        f'1. 先给读音（中文字给拼音，英文词给音标或朗读提示）\n'
        f'2. 用1-2句话解释含义——如果上下文里是特殊/引申用法，优先解释这个用法对应的含义\n'
        f'3. 如果能帮助理解，补一个简短例句，没必要就不加\n'
        f'4. 全部用中文输出，总长控制在80字以内\n\n'
        f'上下文（供参考，不用逐句复述）：{context[:300]}\n\n'
        f'请解释：「{word}」'
    )
    chat_req = M.GenericChatRequest(
        messages=[M.UserMessage(content=[M.TextContent(text=prompt)])],
        api_format=M.BaseChatRequest.API_FORMAT_GENERIC,
        temperature=0.3, max_tokens=300, is_stream=False,
    )
    if _EXPLAIN_REASONING_EFFORT:
        chat_req.reasoning_effort = _EXPLAIN_REASONING_EFFORT
    detail = M.ChatDetails(
        compartment_id=_OCI_CFG['tenancy'],
        serving_mode=M.OnDemandServingMode(model_id=_GROK_MODEL),
        chat_request=chat_req,
    )
    resp = client.chat(detail)
    choices = resp.data.chat_response.choices
    if not choices:
        return ''
    content = choices[0].message.content
    if isinstance(content, list):
        return ''.join(getattr(p, 'text', '') for p in content)
    return str(content)


# ─── Supabase helpers ─────────────────────────────────────────────────────────
_SB_URL = os.environ.get('SUPABASE_URL', '').rstrip('/')
_SB_KEY = os.environ.get('SUPABASE_SERVICE_KEY', '')

def _sb_ok():
    return bool(_SB_URL and _SB_KEY)

def _sb_hdrs():
    return {
        'apikey': _SB_KEY,
        'Authorization': f'Bearer {_SB_KEY}',
        'Content-Type': 'application/json',
    }

def sb_save(book_id: str, title: str, cover, paragraphs: list, lang: str) -> bool:
    if not _sb_ok():
        return False
    try:
        payload = {'id': book_id, 'title': title, 'cover': cover,
                   'paragraphs': paragraphs, 'lang': lang}
        r = _http.post(
            f'{_SB_URL}/rest/v1/books',
            headers={**_sb_hdrs(), 'Prefer': 'return=minimal'},
            json=payload,
            timeout=15,
        )
        if r.status_code in (200, 201):
            return True
        # cover column may not exist — retry without it
        payload.pop('cover', None)
        r2 = _http.post(
            f'{_SB_URL}/rest/v1/books',
            headers={**_sb_hdrs(), 'Prefer': 'return=minimal'},
            json=payload,
            timeout=15,
        )
        return r2.status_code in (200, 201)
    except Exception:
        return False

def sb_get(book_id: str):
    if not _sb_ok():
        return None
    try:
        r = _http.get(
            f'{_SB_URL}/rest/v1/books?id=eq.{book_id}&select=*',
            headers=_sb_hdrs(),
            timeout=10,
        )
        data = r.json()
        return data[0] if isinstance(data, list) and data else None
    except Exception:
        return None

def sb_list() -> list:
    """Return all books metadata (no paragraphs) newest first."""
    if not _sb_ok():
        return []
    try:
        r = _http.get(
            f'{_SB_URL}/rest/v1/books?select=id,title,cover,lang,created_at&order=created_at.desc',
            headers=_sb_hdrs(),
            timeout=10,
        )
        data = r.json()
        if isinstance(data, list):
            return data
        # cover column may not exist — retry without it
        r2 = _http.get(
            f'{_SB_URL}/rest/v1/books?select=id,title,lang,created_at&order=created_at.desc',
            headers=_sb_hdrs(),
            timeout=10,
        )
        data2 = r2.json()
        return data2 if isinstance(data2, list) else []
    except Exception:
        return []

def sb_delete(book_id: str) -> bool:
    if not _sb_ok():
        return False
    try:
        r = _http.delete(
            f'{_SB_URL}/rest/v1/books?id=eq.{book_id}',
            headers=_sb_hdrs(),
            timeout=10,
        )
        return r.status_code in (200, 204)
    except Exception:
        return False

def sb_set_progress(book_id: str, last_para: int) -> bool:
    """跨设备阅读进度：写 books.last_para。列不存在（老库没跑迁移SQL）时静默失败，
    不影响本地localStorage进度，只是不跨设备同步。"""
    if not _sb_ok():
        return False
    try:
        r = _http.patch(
            f'{_SB_URL}/rest/v1/books?id=eq.{book_id}',
            headers={**_sb_hdrs(), 'Prefer': 'return=minimal'},
            json={'last_para': last_para},
            timeout=8,
        )
        return r.status_code in (200, 204)
    except Exception:
        return False

def sb_get_progress(book_id: str):
    if not _sb_ok():
        return None
    try:
        r = _http.get(
            f'{_SB_URL}/rest/v1/books?id=eq.{book_id}&select=last_para',
            headers=_sb_hdrs(),
            timeout=8,
        )
        if r.status_code != 200:
            return None
        data = r.json()
        return (data[0].get('last_para') if data else None) if isinstance(data, list) else None
    except Exception:
        return None


# ─── Vocabulary (生词表) ──────────────────────────────────────────────────────
VOCAB_SETUP_SQL = (
    'CREATE TABLE IF NOT EXISTS vocab (\n'
    '  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),\n'
    '  book_id text NOT NULL,\n'
    '  book_title text,\n'
    '  word text NOT NULL,\n'
    '  explanation text,\n'
    '  context text,\n'
    '  lookup_count integer NOT NULL DEFAULT 1,\n'
    '  created_at timestamptz NOT NULL DEFAULT now()\n'
    ');\n'
    'CREATE INDEX IF NOT EXISTS vocab_book_time ON vocab (book_id, created_at DESC);'
)
# 给已经建过表的老用户迁移用——表已存在时上面那条CREATE TABLE IF NOT EXISTS不会补字段
VOCAB_ADD_COUNT_SQL = (
    'ALTER TABLE vocab ADD COLUMN IF NOT EXISTS lookup_count integer NOT NULL DEFAULT 1;'
)

def sb_vocab_save(book_id: str, book_title: str, word: str,
                  explanation: str, context: str) -> bool:
    if not _sb_ok():
        return False
    try:
        # 同一本书里再次查同一个词：先取旧记录的查询次数做累加，再删旧插新
        # （插新是为了让它回到列表最前面，不是重复堆积；次数要跟着传过去，不能被删了就丢）
        prev_count = None
        try:
            rg = _http.get(f'{_SB_URL}/rest/v1/vocab', headers=_sb_hdrs(),
                           params={'book_id': f'eq.{book_id}', 'word': f'eq.{word}',
                                    'select': 'lookup_count'}, timeout=8)
            if rg.status_code == 200:
                rows = rg.json()
                prev_count = (rows[0].get('lookup_count') or 1) if rows else 0
        except Exception:
            prev_count = None   # lookup_count列还没迁移时GET会非200，退化成不带这个字段
        _http.delete(f'{_SB_URL}/rest/v1/vocab', headers=_sb_hdrs(),
                     params={'book_id': f'eq.{book_id}', 'word': f'eq.{word}'}, timeout=8)
        payload = {'book_id': book_id, 'book_title': book_title, 'word': word,
                   'explanation': explanation, 'context': context[:300]}
        if prev_count is not None:
            payload['lookup_count'] = prev_count + 1
        r = _http.post(
            f'{_SB_URL}/rest/v1/vocab',
            headers={**_sb_hdrs(), 'Prefer': 'return=minimal'},
            json=payload,
            timeout=8,
        )
        return r.status_code in (200, 201)
    except Exception:
        return False

def sb_vocab_list(book_id=None):
    """Return (rows, error). error is None / 'not_configured' / 'table_missing' / message.
    分页拉取全部匹配行——不止1000条也能一次性取全（PostgREST单次请求有行数上限，
    靠offset循环绕开，而不是信任某个固定limit值"够用"）。"""
    if not _sb_ok():
        return None, 'not_configured'
    rows_all = []
    offset, page = 0, 1000
    select_fields = 'id,book_id,book_title,word,explanation,context,created_at,lookup_count'
    while True:
        params = {'select': select_fields,
                  'order': 'created_at.desc', 'limit': str(page), 'offset': str(offset)}
        if book_id:
            params['book_id'] = f'eq.{book_id}'
        try:
            r = _http.get(f'{_SB_URL}/rest/v1/vocab', headers=_sb_hdrs(), params=params, timeout=15)
        except Exception as e:
            return None, str(e)
        if r.status_code != 200:
            try:
                d = r.json()
            except Exception:
                d = {}
            if d.get('code') in ('PGRST205', '42P01'):
                return None, 'table_missing'
            if d.get('code') == '42703' and 'lookup_count' in select_fields:
                # 老表还没跑迁移SQL加lookup_count列——退化成不带这个字段重试（同款见sb_save()的cover列兜底）
                select_fields = 'id,book_id,book_title,word,explanation,context,created_at'
                continue
            return None, d.get('message') or f'HTTP {r.status_code}'
        page_rows = r.json()
        rows_all.extend(page_rows)
        if len(page_rows) < page:
            break
        offset += page
    return rows_all, None


def sb_vocab_words(book_id=None) -> set:
    """已有生词的小写集合，用于判重。分页拉全部（PostgREST默认每页上限1000）。"""
    words = set()
    if not _sb_ok():
        return words
    offset, page = 0, 1000
    while True:
        params = {'select': 'word', 'limit': str(page), 'offset': str(offset)}
        if book_id:
            params['book_id'] = f'eq.{book_id}'
        try:
            r = _http.get(f'{_SB_URL}/rest/v1/vocab', headers=_sb_hdrs(), params=params, timeout=15)
        except Exception:
            break
        if r.status_code != 200:
            break
        rows = r.json()
        for row in rows:
            w = (row.get('word') or '').strip().lower()
            if w:
                words.add(w)
        if len(rows) < page:
            break
        offset += page
    return words


def sb_vocab_insert_new(book_id: str, book_title: str, word: str,
                         explanation: str, context: str) -> bool:
    """纯插入，不delete不覆盖——和 sb_vocab_save() 的去重置顶逻辑分开，
    专门给外部写入场景用，调用前应该已经用 sb_vocab_words() 判过重。"""
    if not _sb_ok():
        return False
    try:
        r = _http.post(
            f'{_SB_URL}/rest/v1/vocab',
            headers={**_sb_hdrs(), 'Prefer': 'return=minimal'},
            json={'book_id': book_id, 'book_title': book_title, 'word': word,
                  'explanation': explanation, 'context': (context or '')[:300]},
            timeout=8,
        )
        return r.status_code in (200, 201)
    except Exception:
        return False


def sb_vocab_bump(word: str):
    """外部应用重复提交同一个词：不新增记录，把已有行（不分大小写、不分book）的
    lookup_count都+1。PostgREST的PATCH不支持"列=列+1"表达式，所以要先GET当前值再写回。
    返回新的次数；列还没跑迁移SQL时GET会非200，直接放弃bump返回None（外部API仍正常返回duplicate）。"""
    if not _sb_ok():
        return None
    try:
        rg = _http.get(f'{_SB_URL}/rest/v1/vocab', headers=_sb_hdrs(),
                       params={'word': f'ilike.{word}', 'select': 'id,lookup_count'}, timeout=8)
    except Exception:
        return None
    if rg.status_code != 200:
        return None
    new_count = None
    for row in rg.json():
        rid = row.get('id')
        if not rid:
            continue
        new_count = (row.get('lookup_count') or 1) + 1
        try:
            _http.patch(f'{_SB_URL}/rest/v1/vocab', headers=_sb_hdrs(),
                        params={'id': f'eq.{rid}'}, json={'lookup_count': new_count}, timeout=8)
        except Exception:
            pass
    return new_count


def sb_vocab_delete_many(ids: list) -> int:
    """按id批量删除，返回请求的条数（Supabase delete不回传删了几条，
    成功即认为全部生效——ids来自前端已加载的列表，不存在id-不匹配的情况）。"""
    if not _sb_ok() or not ids:
        return 0
    deleted = 0
    batch = 200
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        try:
            r = _http.delete(
                f'{_SB_URL}/rest/v1/vocab', headers=_sb_hdrs(),
                params={'id': 'in.(' + ','.join(chunk) + ')'}, timeout=15,
            )
            if r.status_code in (200, 204):
                deleted += len(chunk)
        except Exception:
            pass
    return deleted


def sb_vocab_insert_many(rows: list) -> int:
    """批量插入（分批避免单次payload过大），返回实际插入条数。"""
    if not _sb_ok() or not rows:
        return 0
    inserted = 0
    batch = 300
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        try:
            r = _http.post(
                f'{_SB_URL}/rest/v1/vocab',
                headers={**_sb_hdrs(), 'Prefer': 'return=minimal'},
                json=chunk, timeout=30,
            )
            if r.status_code in (200, 201):
                inserted += len(chunk)
        except Exception:
            pass
    return inserted


VOCAB_IMPORT_SEP = re.compile(r'^-{5,}\s*$', re.MULTILINE)

def parse_vocab_export(text: str) -> list:
    """解析"生词本"类App导出的txt（每条生词一块，用长横线分隔）。
    每块第1个非空行=词头，第2行是词典名（每条都一样，丢弃），其余是解释。"""
    entries = []
    blocks = VOCAB_IMPORT_SEP.split(text)
    for bi, block in enumerate(blocks):
        lines = [ln.strip() for ln in block.splitlines()]
        lines = [ln for ln in lines if ln]
        if bi == 0:
            # 第一块前面没有分隔线，混了文件头（"生词本"+时间戳），先去掉
            while lines and (lines[0] == '生词本' or re.match(r'^\d{4}-\d\d-\d\d', lines[0])):
                lines.pop(0)
        if len(lines) < 2:
            continue
        word = lines[0]
        explanation = '\n'.join(lines[2:]).strip()
        if word and explanation:
            entries.append({'word': word, 'explanation': explanation})
    return entries


def parse_vocab_import_text(text: str) -> list:
    """导入既接受词典App的txt导出格式，也接受本应用自己"导出生词"功能生成的JSON
    （数组，每项{word,explanation,context,book_title,book_id}）——先按JSON试，
    不是合法的词条数组再退回txt解析，两种格式复用同一套判重/插入逻辑。"""
    stripped = text.strip()
    if stripped.startswith('['):
        try:
            data = json.loads(stripped)
            if isinstance(data, list):
                out = [item for item in data
                       if isinstance(item, dict) and (item.get('word') or '').strip()]
                if out:
                    return out
        except Exception:
            pass
    return parse_vocab_export(text)


try:
    from wordfreq import zipf_frequency
    _WORDFREQ_OK = True
except Exception:
    _WORDFREQ_OK = False

_WORD_TOKEN_RE = re.compile(r"[A-Za-z']+")

def predict_unknown_words(book_text: str, known_hard_words: set) -> dict:
    """基于用户生词本（已经查过、确认不认识的词）估一个"个人难度阈值"——
    用这些词在通用语料里的罕见程度（wordfreq的zipf分，越低越生僻，0=语料库里没见过）
    取中位数当阈值，再扫新文章里没查过的词，罕见程度达到或超过这个阈值的就当候选生词。
    纯统计启发式（不是语义/语境理解），词量太少时阈值不可靠，直接跳过不预测。"""
    if not _WORDFREQ_OK:
        return {'predicted': [], 'error': 'wordfreq_unavailable'}
    hard_scores = []
    for w in known_hard_words:
        w = (w or '').strip()
        if w.isascii() and w.isalpha() and len(w) >= 3:
            z = zipf_frequency(w.lower(), 'en', wordlist='large')
            if z > 0:
                hard_scores.append(z)
    if len(hard_scores) < 15:
        return {'predicted': [], 'insufficient_data': True, 'basis_count': len(hard_scores)}
    hard_scores.sort()
    threshold = hard_scores[len(hard_scores) // 2]

    known_lower = {(w or '').strip().lower() for w in known_hard_words}
    candidates = {}
    for m in _WORD_TOKEN_RE.finditer(book_text):
        w = m.group(0)
        if len(w) < 4 or not w.isascii():
            continue
        lw = w.lower()
        if lw in known_lower or lw in candidates:
            continue
        z = zipf_frequency(lw, 'en', wordlist='large')
        if z == 0.0 or z <= threshold:
            candidates[lw] = z
    ranked = sorted(candidates.items(), key=lambda kv: kv[1])
    return {'predicted': [w for w, _ in ranked[:600]],
            'basis_count': len(hard_scores), 'threshold': round(threshold, 2)}


VOCAB_API_KEY = os.environ.get('VOCAB_API_KEY', '')

def _vocab_api_authed() -> bool:
    if not VOCAB_API_KEY:
        return False
    got = request.headers.get('X-API-Key', '')
    if not got:
        auth = request.headers.get('Authorization', '')
        if auth.startswith('Bearer '):
            got = auth[7:]
    return got == VOCAB_API_KEY


# ─── Language detection ───────────────────────────────────────────────────────

def detect_lang(text: str) -> str:
    cjk = sum(1 for c in text if '一' <= c <= '鿿')
    return 'z' if cjk / max(len(text), 1) > 0.08 else 'a'


# ─── Text utilities ───────────────────────────────────────────────────────────

def split_paragraphs(text: str) -> list:
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    blocks = re.split(r'\n{2,}', text.strip())
    result = []
    for block in blocks:
        block = re.sub(r'\s+', ' ', block).strip()
        if len(block) < 8:
            continue
        if len(block) > 500:
            sents = re.split(r'(?<=[。！？.!?])\s*', block)
            chunk = ''
            for s in sents:
                if len(chunk) + len(s) <= 450:
                    chunk += s
                else:
                    if chunk.strip():
                        result.append(chunk.strip())
                    chunk = s
            if chunk.strip():
                result.append(chunk.strip())
        else:
            result.append(block)
    return result


# ─── File extractors ──────────────────────────────────────────────────────────

def extract_pdf(data: bytes) -> str:
    try:
        import fitz
        doc = fitz.open(stream=data, filetype='pdf')
        return '\n\n'.join(page.get_text() for page in doc)
    except ImportError:
        pass
    try:
        from pdfminer.high_level import extract_text
        return extract_text(io.BytesIO(data))
    except ImportError:
        raise RuntimeError('PDF needs: pip install pymupdf  or  pip install pdfminer.six')


def extract_epub(data: bytes) -> str:
    try:
        import tempfile, ebooklib
        from ebooklib import epub
        from html.parser import HTMLParser

        class Stripper(HTMLParser):
            def __init__(self):
                super().__init__(); self.parts = []
            def handle_data(self, d):
                if d.strip(): self.parts.append(d)

        with tempfile.NamedTemporaryFile(suffix='.epub', delete=False) as f:
            f.write(data)
            tmp_path = f.name
        try:
            book = epub.read_epub(tmp_path)
        finally:
            os.unlink(tmp_path)
        chapters = []
        for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
            s = Stripper()
            s.feed(item.get_content().decode('utf-8', errors='replace'))
            chapters.append('\n'.join(s.parts))
        return '\n\n'.join(chapters)
    except ImportError:
        raise RuntimeError('EPUB needs: pip install ebooklib')


def extract_docx(data: bytes) -> str:
    try:
        from docx import Document
        doc = Document(io.BytesIO(data))
        return '\n\n'.join(p.text for p in doc.paragraphs if p.text.strip())
    except ImportError:
        raise RuntimeError('DOCX needs: pip install python-docx')


def extract_doc(data: bytes) -> str:
    """Extract text from old binary .doc (Word 97-2003) via OLE2 parsing."""
    import struct, re

    # Some .doc files are actually OOXML — try python-docx first
    try:
        from docx import Document
        text = '\n\n'.join(p.text for p in Document(io.BytesIO(data)).paragraphs if p.text.strip())
        if len(text) > 50:
            return text
    except Exception:
        pass

    # OLE2 binary .doc: scan WordDocument stream for UTF-16LE text runs
    try:
        import olefile
        if not olefile.isOleFile(io.BytesIO(data)):
            raise ValueError('Not OLE2')
        ole = olefile.OleFileIO(io.BytesIO(data))
        try:
            stream = ole.openstream('WordDocument').read()
        finally:
            ole.close()

        parts, run = [], []
        i = 0
        while i < len(stream) - 1:
            try:
                cp = struct.unpack_from('<H', stream, i)[0]
                ch = chr(cp)
                if 0x20 <= cp < 0xD800 and ch.isprintable():
                    run.append(ch)
                elif cp in (0x000D, 0x0007, 0x000C):   # paragraph / page break
                    if run:
                        parts.append(''.join(run)); run = []
                    parts.append('\n')
                elif run:
                    parts.append(''.join(run)); run = []
            except Exception:
                pass
            i += 2
        if run:
            parts.append(''.join(run))

        text = re.sub(r'\n{3,}', '\n\n', ''.join(parts)).strip()
        if len(text) > 50:
            return text
    except ImportError:
        pass
    except Exception:
        pass

    raise RuntimeError('.doc 解析失败，建议在 Word 中另存为 .docx 格式后重试')


# ─── Cover helpers ────────────────────────────────────────────────────────────

_COVER_GRADS = [
    ('#1a3860','#2d6ba8'),('#5a1a20','#a83030'),('#1a5a28','#2da842'),
    ('#3a1a60','#7030a8'),('#5a3a10','#a87020'),('#0e4a50','#1a8090'),
]

def _svg_cover(title: str) -> str:
    """Generate an SVG cover with gradient background + first letter."""
    i = (ord(title[0]) if title else 65) % len(_COVER_GRADS)
    c1, c2 = _COVER_GRADS[i]
    letter = (title[0] if title else '?').upper()
    short = title[:20].replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 160">'
        f'<defs><linearGradient id="g" x1="0.2" y1="0" x2="0.8" y2="1">'
        f'<stop offset="0%" stop-color="{c1}"/>'
        f'<stop offset="100%" stop-color="{c2}"/>'
        f'</linearGradient></defs>'
        f'<rect width="120" height="160" fill="url(#g)"/>'
        f'<text x="60" y="76" font-family="serif" font-size="52" font-weight="700" '
        f'fill="rgba(255,255,255,.85)" text-anchor="middle" dominant-baseline="middle">{letter}</text>'
        f'<text x="60" y="134" font-family="sans-serif" font-size="8" '
        f'fill="rgba(255,255,255,.65)" text-anchor="middle">{short}</text>'
        f'</svg>'
    )
    return 'data:image/svg+xml;base64,' + base64.b64encode(svg.encode()).decode()


def extract_cover(data: bytes, filename: str) -> str | None:
    """Return real cover as a base64 data-URL for PDF/EPUB, or None."""
    name = filename.lower()
    try:
        if name.endswith('.pdf'):
            import fitz
            doc = fitz.open(stream=data, filetype='pdf')
            page = doc[0]
            scale = 300 / page.rect.width   # ~300px wide thumbnail
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
            raw = pix.tobytes('jpeg', jpg_quality=80)
            if len(raw) > 300_000:
                return None
            return 'data:image/jpeg;base64,' + base64.b64encode(raw).decode()

        if name.endswith('.epub'):
            import tempfile, ebooklib
            from ebooklib import epub
            with tempfile.NamedTemporaryFile(suffix='.epub', delete=False) as f:
                f.write(data); tmp = f.name
            try:
                book = epub.read_epub(tmp)
            finally:
                os.unlink(tmp)
            for item in book.get_items():
                mt = getattr(item, 'media_type', '') or ''
                if not mt.startswith('image/'):
                    continue
                nm = (item.file_name or '').lower()
                if 'cover' in nm or item.get_type() == ebooklib.ITEM_COVER:
                    raw = item.get_content()
                    if len(raw) > 300_000:
                        return None
                    return f'data:{mt};base64,' + base64.b64encode(raw).decode()
    except Exception:
        pass
    return None


# ─── Edge TTS synthesis ───────────────────────────────────────────────────────

async def _synth_async(text: str, voice: str, rate: str):
    communicate = edge_tts.Communicate(text, voice, rate=rate)
    audio = b''
    timings = []
    async for chunk in communicate.stream():
        if chunk['type'] == 'audio':
            audio += chunk['data']
        elif chunk['type'] in ('WordBoundary', 'SentenceBoundary'):
            timings.append({
                'text': chunk['text'],
                'start': round(chunk['offset'] / 10_000_000, 3),
                'end':   round((chunk['offset'] + chunk['duration']) / 10_000_000, 3),
            })
    return audio, timings


def run_async(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_file('index.html')


@app.route('/status')
def status():
    return jsonify({'backend': 'edge-tts', 'state': 'ready'})


@app.route('/upload', methods=['POST'])
def upload():
    f = request.files.get('file')
    if not f:
        return jsonify({'error': 'No file'}), 400
    name = f.filename.lower()
    data = f.read()
    try:
        if name.endswith(('.txt', '.md', '.text')):
            text = data.decode('utf-8', errors='replace')
        elif name.endswith('.pdf'):
            text = extract_pdf(data)
        elif name.endswith('.epub'):
            text = extract_epub(data)
        elif name.endswith('.docx'):
            text = extract_docx(data)
        elif name.endswith('.doc'):
            text = extract_doc(data)
        else:
            return jsonify({'error': f'Unsupported format: {name.split(".")[-1]}'}), 400
        paras = split_paragraphs(text)
        if not paras:
            return jsonify({'error': 'No text found'}), 400
        lang = detect_lang(' '.join(paras[:10]))
        title = f.filename.rsplit('.', 1)[0] if '.' in f.filename else f.filename
        cover = extract_cover(data, f.filename) or _svg_cover(title)
        book_id = str(uuid.uuid4())
        sb_save(book_id, title, cover, paras, lang)
        return jsonify({'paragraphs': paras, 'lang': lang, 'count': len(paras),
                        'cover': cover, 'book_id': book_id})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/books')
def list_books():
    return jsonify(sb_list())

@app.route('/book/<book_id>')
def get_book(book_id):
    if not re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', book_id):
        return jsonify({'error': 'Invalid ID'}), 400
    book = sb_get(book_id)
    if not book:
        return jsonify({'error': 'Book not found'}), 404
    return jsonify(book)

@app.route('/book/<book_id>/progress', methods=['GET'])
def get_book_progress(book_id):
    if not re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', book_id):
        return jsonify({'error': 'Invalid ID'}), 400
    last_para = sb_get_progress(book_id)
    return jsonify({'last_para': last_para if last_para is not None else 0})

@app.route('/book/<book_id>/progress', methods=['POST'])
def set_book_progress(book_id):
    if not re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', book_id):
        return jsonify({'error': 'Invalid ID'}), 400
    body = request.json or {}
    last_para = body.get('last_para')
    if not isinstance(last_para, int) or last_para < 0:
        return jsonify({'error': 'Invalid last_para'}), 400
    return jsonify({'ok': sb_set_progress(book_id, last_para)})

@app.route('/book/<book_id>', methods=['DELETE'])
def delete_book(book_id):
    if not re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', book_id):
        return jsonify({'error': 'Invalid ID'}), 400
    sb_delete(book_id)
    return jsonify({'ok': True})


# ─── Baidu Pan ────────────────────────────────────────────────────────────────
_BP_KEY    = 'q8WE4EpCsau1oS0MplgMKNBn'
_BP_SECRET = 'PA4MhwB5RE7DacKtoP2i8ikCnNzAqYTD'
_BP_AUTH   = 'https://openapi.baidu.com/oauth/2.0/authorize'
_BP_TOKEN  = 'https://openapi.baidu.com/oauth/2.0/token'
_BP_LIST   = 'https://pan.baidu.com/rest/2.0/xpan/file'
_BP_META   = 'https://pan.baidu.com/rest/2.0/xpan/multimedia'
_BP_UA     = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
              '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')

def _bp_load():
    if not _sb_ok():
        return None
    try:
        r = _http.get(
            f'{_SB_URL}/rest/v1/settings?key=eq.bdpan&select=value',
            headers=_sb_hdrs(), timeout=8)
        d = r.json()
        return d[0]['value'] if isinstance(d, list) and d else None
    except Exception:
        return None

def _bp_save(tok):
    if not _sb_ok():
        return
    try:
        _http.post(
            f'{_SB_URL}/rest/v1/settings',
            headers={**_sb_hdrs(), 'Prefer': 'resolution=merge-duplicates'},
            json={'key': 'bdpan', 'value': tok}, timeout=8)
    except Exception:
        pass

def _bp_refresh(tok):
    import time
    if time.time() < tok.get('issued_at', 0) + tok.get('expires_in', 0) - 300:
        return tok
    try:
        r = _http.get(_BP_TOKEN, params={
            'grant_type': 'refresh_token',
            'refresh_token': tok['refresh_token'],
            'client_id': _BP_KEY,
            'client_secret': _BP_SECRET,
        }, timeout=10)
        n = r.json()
        if 'access_token' in n:
            n['issued_at'] = int(time.time())
            _bp_save(n)
            return n
    except Exception:
        pass
    return tok

@app.route('/bdpan/status')
def bdpan_status():
    tok = _bp_load()
    auth_url = (f'{_BP_AUTH}?response_type=code&client_id={_BP_KEY}'
                f'&redirect_uri=oob&scope=basic,netdisk&display=popup')
    return jsonify({'ok': bool(tok), 'auth_url': auth_url})

@app.route('/bdpan/connect', methods=['POST'])
def bdpan_connect():
    code = (request.json or {}).get('code', '').strip()
    if not code:
        return jsonify({'error': 'code required'}), 400
    try:
        r = _http.get(_BP_TOKEN, params={
            'grant_type': 'authorization_code', 'code': code,
            'client_id': _BP_KEY, 'client_secret': _BP_SECRET,
            'redirect_uri': 'oob',
        }, timeout=10)
        d = r.json()
        if 'access_token' not in d:
            return jsonify({'error': d.get('error_description', '授权失败')}), 400
        import time
        d['issued_at'] = int(time.time())
        _bp_save(d)
        return jsonify({'ok': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/bdpan/disconnect', methods=['POST'])
def bdpan_disconnect():
    if _sb_ok():
        try:
            _http.delete(f'{_SB_URL}/rest/v1/settings?key=eq.bdpan',
                         headers=_sb_hdrs(), timeout=8)
        except Exception:
            pass
    return jsonify({'ok': True})

@app.route('/bdpan/files')
def bdpan_files():
    tok = _bp_load()
    if not tok:
        return jsonify({'error': 'not_authorized'}), 401
    tok = _bp_refresh(tok)
    at = tok['access_token']
    dir_path = request.args.get('dir', '/')
    try:
        r = _http.get(_BP_LIST, params={
            'method': 'list', 'dir': dir_path, 'access_token': at,
            'order': 'name', 'start': 0, 'limit': 200, 'web': 1,
        }, timeout=15)
        d = r.json()
        if d.get('errno', 0) != 0:
            return jsonify({'error': f'百度网盘 errno {d.get("errno")}'}), 400
        EXTS = {'txt', 'epub', 'pdf', 'docx', 'doc', 'md'}
        files = []
        for f in d.get('list', []):
            nm = f.get('server_filename', '')
            ext = nm.rsplit('.', 1)[-1].lower() if '.' in nm else ''
            files.append({
                'fsid': f['fs_id'], 'name': nm, 'path': f['path'],
                'isdir': bool(f.get('isdir', 0)), 'size': f.get('size', 0),
                'supported': ext in EXTS, 'ext': ext,
            })
        return jsonify({'files': files, 'dir': dir_path})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/bdpan/import', methods=['POST'])
def bdpan_import():
    body = request.json or {}
    fsid = body.get('fsid')
    filename = body.get('name', 'file')
    tok = _bp_load()
    if not tok:
        return jsonify({'error': 'not_authorized'}), 401
    tok = _bp_refresh(tok)
    at = tok['access_token']
    if not fsid:
        return jsonify({'error': 'fsid required'}), 400
    try:
        r = _http.get(_BP_META, params={
            'method': 'filemetas', 'fsids': f'[{fsid}]',
            'dlink': 1, 'access_token': at, 'extra': 1,
        }, timeout=10)
        meta = r.json()
        if meta.get('errno', 0) != 0:
            return jsonify({'error': f'元数据 errno {meta.get("errno")}'}), 400
        items = meta.get('list', [])
        if not items:
            return jsonify({'error': '文件不存在'}), 404
        dlink = items[0].get('dlink', '')
        if not dlink:
            return jsonify({'error': '无下载链接'}), 400
        dl = _http.get(dlink, params={'access_token': at},
                       headers={'User-Agent': _BP_UA},
                       timeout=60, allow_redirects=True)
        if dl.status_code != 200:
            return jsonify({'error': f'下载失败 HTTP {dl.status_code}'}), 400
        data = dl.content
        nl = filename.lower()
        if nl.endswith(('.txt', '.md', '.text')):
            text = data.decode('utf-8', errors='replace')
        elif nl.endswith('.pdf'):
            text = extract_pdf(data)
        elif nl.endswith('.epub'):
            text = extract_epub(data)
        elif nl.endswith('.docx'):
            text = extract_docx(data)
        elif nl.endswith('.doc'):
            text = extract_doc(data)
        else:
            return jsonify({'error': '不支持的格式'}), 400
        paras = split_paragraphs(text)
        if not paras:
            return jsonify({'error': '未提取到文本'}), 400
        lang = detect_lang(' '.join(paras[:10]))
        title = filename.rsplit('.', 1)[0] if '.' in filename else filename
        cover = extract_cover(data, filename) or _svg_cover(title)
        book_id = str(uuid.uuid4())
        sb_save(book_id, title, cover, paras, lang)
        return jsonify({'paragraphs': paras, 'lang': lang, 'count': len(paras),
                        'cover': cover, 'book_id': book_id, 'title': title})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/synthesize', methods=['POST'])
def synthesize():
    body = request.json or {}
    text = (body.get('text') or '').strip()
    if not text:
        return jsonify({'error': 'Empty text'}), 400

    lang = body.get('lang') or detect_lang(text)
    default_voice = 'zh-CN-XiaoxiaoNeural' if lang == 'z' else 'en-US-JennyNeural'
    voice = body.get('voice') or default_voice
    speed = float(body.get('speed', 1.0))

    rate_pct = int((speed - 1.0) * 100)
    rate_str = f'+{rate_pct}%' if rate_pct >= 0 else f'{rate_pct}%'

    try:
        audio, timings = run_async(_synth_async(text, voice, rate_str))
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    if not audio:
        return jsonify({'error': 'No audio returned'}), 500

    return Response(
        audio,
        mimetype='audio/mpeg',
        headers={
            'X-Timings': json.dumps(timings, ensure_ascii=True),
            'Access-Control-Expose-Headers': 'X-Timings',
        }
    )


@app.route('/explain', methods=['POST'])
def explain():
    if _OCI_CFG is None:
        return jsonify({'error': 'OCI 未配置，解释功能不可用'}), 503
    body = request.json or {}
    word = (body.get('word') or '').strip()
    context = body.get('context') or ''
    lang = body.get('lang') or 'z'
    if not word:
        return jsonify({'error': 'empty word'}), 400
    try:
        explanation = _call_oci_explain(word, context, lang)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    book_id = (body.get('book_id') or '').strip()
    saved = False
    if book_id and explanation:
        saved = sb_vocab_save(book_id, (body.get('book_title') or '')[:200],
                              word, explanation, context)
    return jsonify({'explanation': explanation, 'saved': saved})


@app.route('/vocab')
def vocab_list():
    rows, err = sb_vocab_list(request.args.get('book_id') or None)
    if err == 'table_missing':
        return jsonify({'error': 'table_missing', 'sql': VOCAB_SETUP_SQL}), 503
    if err == 'not_configured':
        return jsonify({'error': '云端存储未配置'}), 503
    if err:
        return jsonify({'error': err}), 502
    return jsonify(rows)


@app.route('/vocab', methods=['POST'])
def vocab_add():
    """给外部应用用的写入接口，需要 X-API-Key（或 Authorization: Bearer）头匹配
    VOCAB_API_KEY 环境变量。只增不覆盖：词（不分大小写）已经存在就跳过插入，
    但会把已有行的lookup_count+1（见sb_vocab_bump），不delete不改写其他字段。"""
    if not _vocab_api_authed():
        return jsonify({'error': 'unauthorized'}), 401
    if not _sb_ok():
        return jsonify({'error': '云端存储未配置'}), 503
    body = request.json or {}
    word = (body.get('word') or '').strip()
    if not word:
        return jsonify({'error': 'empty word'}), 400
    if word.lower() in sb_vocab_words():
        visits = sb_vocab_bump(word)
        resp = {'added': False, 'reason': 'duplicate'}
        if visits is not None:
            resp['visits'] = visits
        return jsonify(resp)
    book_id = (body.get('book_id') or 'external').strip()
    book_title = (body.get('book_title') or '外部应用')[:200]
    explanation = body.get('explanation') or ''
    context = body.get('context') or ''
    ok = sb_vocab_insert_new(book_id, book_title, word, explanation, context)
    return jsonify({'added': ok})


_UUID_RE = re.compile(r'^[0-9a-fA-F-]{8,40}$')
_BOOK_ID_RE = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')

@app.route('/vocab/predict')
def vocab_predict():
    """给阅读器用：书打开时调一次，基于生词本历史，预测这本书里"没查过但大概率
    也不认识"的词，前端拿回词表提前标出来（不用等长按才发现是生词）。"""
    book_id = request.args.get('book_id', '')
    if not _BOOK_ID_RE.match(book_id):
        return jsonify({'error': 'invalid book_id'}), 400
    book = sb_get(book_id)
    if not book:
        return jsonify({'error': 'book not found'}), 404
    if (book.get('lang') or 'z') != 'a':
        return jsonify({'predicted': [], 'reason': 'non_english'})
    text = '\n'.join(book.get('paragraphs') or [])
    known = sb_vocab_words()
    return jsonify(predict_unknown_words(text, known))

@app.route('/vocab', methods=['DELETE'])
def vocab_delete():
    """删除生词表里选中的若干条，按id（前端已有的列表数据）。"""
    if not _sb_ok():
        return jsonify({'error': '云端存储未配置'}), 503
    body = request.json or {}
    ids = [i for i in (body.get('ids') or []) if isinstance(i, str) and _UUID_RE.match(i)]
    if not ids:
        return jsonify({'error': 'no valid ids'}), 400
    deleted = sb_vocab_delete_many(ids)
    return jsonify({'deleted': deleted})


@app.route('/vocab/import', methods=['POST'])
def vocab_import():
    """导入"生词本"类App导出的txt文件。只增不覆盖：文件里的词只要已经在表里
    存在（不限哪本书），直接跳过——绝不delete或改写任何已有记录。"""
    if not _sb_ok():
        return jsonify({'error': '云端存储未配置'}), 503
    text = None
    if 'file' in request.files:
        raw = request.files['file'].read()
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            text = raw.decode('gb18030', errors='ignore')
    else:
        text = (request.json or {}).get('text')
    if not text:
        return jsonify({'error': 'no file/text'}), 400

    parsed = parse_vocab_import_text(text)
    if not parsed:
        return jsonify({'error': '没有解析出任何生词，文件格式不认识'}), 400

    existing = sb_vocab_words()
    seen_in_file = set()
    to_insert = []
    skipped_existing = 0
    skipped_dup_in_file = 0
    for e in parsed:
        word = (e.get('word') or '').strip()
        if not word:
            continue
        key = word.lower()
        if key in existing:
            skipped_existing += 1
            continue
        if key in seen_in_file:
            skipped_dup_in_file += 1
            continue
        seen_in_file.add(key)
        to_insert.append({
            'book_id': (e.get('book_id') or 'imported'),
            'book_title': (e.get('book_title') or '导入生词本')[:200],
            'word': word,
            'explanation': (e.get('explanation') or '')[:4000],
            'context': (e.get('context') or '')[:300],
        })

    inserted = sb_vocab_insert_many(to_insert)
    return jsonify({
        'total_parsed': len(parsed),
        'inserted': inserted,
        'skipped_existing': skipped_existing,
        'skipped_duplicate_in_file': skipped_dup_in_file,
    })


if __name__ == '__main__':
    port = int(os.environ.get('PORT', sys.argv[1] if len(sys.argv) > 1 else 7860))
    print(f'[Book Reader – Edge TTS]  http://localhost:{port}')
    print('  Online TTS via Microsoft Edge – no local model required.')
    print('  Press Ctrl+C to stop.')
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
