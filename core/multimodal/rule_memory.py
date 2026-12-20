"""Evidence-preserving online rule retrieval; no benchmark labels or stored questions."""
from __future__ import annotations
import hashlib
import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence


KINDS = ('positive', 'negative')
STORES = ('text', 'evidence')
QUERY_MODES = ('text', 'image_text')
VALID_SOURCE_ROLES = (
    'teacher', 'student_1', 'student_2', 'student_3', 'student_4',
    'v2_teacher', 'v2_student_1', 'v2_student_2', 'v2_student_3', 'v2_student_4',
    'v2_student_5', 'v2_student_6', 'v2_student_7', 'v2_student_8', 'v2_student_9',
)


def _paragraph(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Rule condition and instruction must be nonempty')
    return ' '.join(value.split())


def _raw_cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left)!=len(right) or not left: raise ValueError('Embedding dimension mismatch')
    if any(not math.isfinite(x) for x in (*left,*right)): raise ValueError('Nonfinite embedding')
    denominator=math.sqrt(sum(x*x for x in left))*math.sqrt(sum(x*x for x in right))
    if denominator==0: raise ValueError('Zero embedding')
    value=sum(a*b for a,b in zip(left,right))/denominator
    return max(-1.0,min(1.0,value))


def _question_tokens(value: str) -> tuple[str, ...]:
    normalized=unicodedata.normalize('NFKC',value).casefold()
    return tuple(re.findall(r'\w+',normalized,flags=re.UNICODE))


def assert_no_source_question(value: str, original_question: str) -> None:
    """Reject question marks and punctuation-insensitive copies of the source question.

    This deterministic guard cannot prove that a paraphrase is absent.
    """
    if not isinstance(value,str) or not isinstance(original_question,str) or not original_question.strip():
        raise ValueError('Question guard requires nonempty source question')
    if '?' in value or '？' in value: raise ValueError('Stored rule or trajectory contains a question mark')
    tokens=_question_tokens(value)
    prefix,separator,clause=original_question.rpartition('\n\nQuestion:\n')
    candidates=(original_question,clause) if separator else (original_question,)
    for candidate in candidates:
        q=_question_tokens(candidate)
        if q and any(tokens[i:i+len(q)]==q for i in range(len(tokens)-len(q)+1)):
            raise ValueError('Rule or trajectory repeats the original question')


def assert_no_specific_question_literal(rule: str, original_question: str) -> None:
    """Keep explicit OCR target literals out of general rule text.

    This is a conservative lexical check, not a guarantee of semantic generality.
    Full candidate trajectories may still mention the pictured content.
    """
    source=unicodedata.normalize('NFKC',original_question).casefold()
    stop={'a','an','the','is','are','was','were','does','do','did','on','in','at','of','to','for','from','with','that','which','what','where','how','shown','written','mentioned','printed','appears','appear'}
    target=re.findall(r"\b(?:word|letter|number|name)\s+['\"‘“]?([\w-]+)",source)
    stored=set(_question_tokens(rule))
    if any(x not in stop and x in stored for x in target):
        raise ValueError('Rule repeats a specific literal from the source question')


def image_sha(path: str) -> str:
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class RuleEntry:
    rule_id: str
    kind: str
    sample_index: int
    text: str
    vector: tuple[float, ...]
    source_role: str
    image_path: str | None = None
    image_hash: str | None = None
    trajectory: str | None = None

    def __post_init__(self):
        if not self.rule_id or self.kind not in KINDS or self.sample_index<0:
            raise ValueError('Invalid rule identity')
        if not self.text.startswith('适用条件：') or '；规则：' not in self.text or '\n' in self.text or '?' in self.text or '？' in self.text:
            raise ValueError('Rule must be a single condition plus instruction paragraph')
        if self.source_role not in VALID_SOURCE_ROLES:
            raise ValueError('Invalid candidate source role')
        if not self.vector or any(not math.isfinite(x) for x in self.vector) or not any(self.vector):
            raise ValueError('Rule vector must be finite and nonzero')
        evidence=(self.image_path,self.image_hash,self.trajectory)
        if any(x is not None for x in evidence) and not all(isinstance(x,str) and x for x in evidence):
            raise ValueError('Incomplete rule evidence')
        if self.trajectory is not None and ('?' in self.trajectory or '？' in self.trajectory):
            raise ValueError('Stored trajectory contains a question mark')
        if self.image_hash is not None and (len(self.image_hash)!=64 or any(c not in '0123456789abcdef' for c in self.image_hash)):
            raise ValueError('Invalid evidence image hash')

    def to_dict(self) -> dict[str, Any]:
        result=asdict(self)
        result["vector"]=list(self.vector)
        if self.image_path is None:
            for key in ('image_path','image_hash','trajectory'): result.pop(key)
        return result

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> 'RuleEntry':
        permitted={'rule_id','kind','sample_index','text','vector','source_role','image_path','image_hash','trajectory'}
        if set(obj)-permitted: raise ValueError('Rule entry contains unexpected fields')
        return cls(obj['rule_id'],obj['kind'],int(obj['sample_index']),obj['text'],tuple(obj['vector']),
                   obj['source_role'],obj.get('image_path'),obj.get('image_hash'),obj.get('trajectory'))


def create_rule(*, rule_id: str, kind: str, sample_index: int, condition: str, instruction: str,
                vector: Sequence[float], source_role: str, candidate_call: dict[str, Any],
                store: str, original_question: str) -> RuleEntry:
    """Use actual selected candidate evidence, and never store the source question."""
    if store not in STORES or kind not in KINDS or sample_index<0 or not rule_id:
        raise ValueError('Invalid rule identity or store')
    if candidate_call.get('role') != source_role or source_role not in VALID_SOURCE_ROLES:
        raise ValueError('Rule source differs from selected candidate')
    text=f"适用条件：{_paragraph(condition)}；规则：{_paragraph(instruction)}"
    assert_no_source_question(text,original_question)
    assert_no_specific_question_literal(text,original_question)
    values=tuple(float(x) for x in vector)
    if not values or any(not math.isfinite(x) for x in values) or not any(values):
        raise ValueError('Rule vector must be finite and nonzero')
    if store=='text': return RuleEntry(rule_id,kind,sample_index,text,values,source_role)
    paths=candidate_call.get('image_paths'); hashes=candidate_call.get('image_hashes')
    if not isinstance(paths,list) or not isinstance(hashes,list) or not paths or len(paths)!=len(hashes):
        raise ValueError('Expected the actual candidate image input')
    actual=image_sha(paths[0])
    if hashes[0]!=actual: raise ValueError('Candidate image hash mismatch')
    trace=candidate_call.get('response',{}).get('content')
    if not isinstance(trace,str) or not trace.strip(): raise ValueError('Candidate trajectory is empty')
    assert_no_source_question(trace,original_question)
    return RuleEntry(rule_id,kind,sample_index,text,values,source_role,paths[0],actual,trace)


@dataclass(frozen=True)
class FrozenThreshold:
    value: float
    query_mode: str
    development_ids: tuple[str, ...]
    provenance_sha256: str
    identity: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if self.query_mode not in QUERY_MODES or not math.isfinite(self.value) or not -1 <= self.value <= 1:
            raise ValueError('Invalid similarity threshold')
        if not self.development_ids or len(set(self.development_ids))!=len(self.development_ids):
            raise ValueError('Need unique independent development IDs')
        if len({k for k,_ in self.identity})!=len(self.identity): raise ValueError('Duplicate threshold identity')
        if len(self.provenance_sha256)!=64 or any(c not in '0123456789abcdef' for c in self.provenance_sha256):
            raise ValueError('Frozen threshold requires development provenance hash')

    def require_disjoint(self, evaluation_ids: Sequence[str]) -> None:
        if set(self.development_ids).intersection(evaluation_ids):
            raise ValueError('Development and evaluation samples overlap')


def retrieve(rules: Sequence[RuleEntry], query_vector: Sequence[float], sample_index: int,
             threshold: FrozenThreshold, query_mode: str, *, top_k: int = 30) -> list[dict[str, Any]]:
    """Only rule text vectors enter matching; retain per-rule scores and filtering reasons."""
    if query_mode!=threshold.query_mode or not 0<top_k<=30: raise ValueError('Invalid retrieval configuration')
    q=tuple(float(x) for x in query_vector)
    if not q or any(not math.isfinite(x) for x in q) or not any(q): raise ValueError('Invalid query vector')
    if any(rule.sample_index>=sample_index for rule in rules):
        raise ValueError('Current or future rule in online memory')
    ids=[r.rule_id for r in rules]
    if len(set(ids))!=len(ids): raise ValueError('Duplicate rule IDs')
    out=[]
    for kind in KINDS:
        ranked=sorted(((_raw_cosine(q,r.vector),r) for r in rules if r.kind==kind),
                      key=lambda pair:(-pair[0],pair[1].sample_index,pair[1].rule_id))
        for rank,(score,rule) in enumerate(ranked,1):
            out.append({'rule_id':rule.rule_id,'kind':kind,'sample_index':rule.sample_index,
                        'similarity':score,'rank_in_kind':rank,'above_threshold':score>=threshold.value,
                        'top_k':rank<=top_k,'verification':None,'verification_status':'not_checked','verification_reason':None,
                        'injected':False,'context_truncated':False,
                        'reason':('outside_top_k' if rank>top_k else 'below_threshold' if score<threshold.value else 'pending_validation')})
    return out


def validate_and_inject(records: list[dict[str, Any]], rules: Sequence[RuleEntry], *,
                        verify: Callable[[RuleEntry], tuple[bool | None, str]],
                        fits: Callable[[Sequence[RuleEntry]], bool],
                        max_injected_per_kind: int | None = None,
                        verify_after_cap: bool = False) -> tuple[list[RuleEntry], list[dict[str, Any]]]:
    """Validate retrieved rules then fit complete rule/evidence units into current context."""
    if max_injected_per_kind is not None and max_injected_per_kind < 1:
        raise ValueError('max_injected_per_kind must be positive')
    lookup={r.rule_id:r for r in rules}; injected=[]; counts={k:0 for k in KINDS}
    for item in records:
        if item['reason']!='pending_validation': continue
        rule=lookup[item['rule_id']]
        at_cap=(max_injected_per_kind is not None and counts[rule.kind]>=max_injected_per_kind)
        if at_cap and not verify_after_cap:
            item['reason']='injection_cap'; continue
        try: verdict, reason=verify(rule)
        except Exception as exc: verdict,reason=None,f'{type(exc).__name__}: {exc}'
        if verdict is not True and verdict is not False and verdict is not None: verdict=None
        bypassed=(verdict is True and reason=='verification_ablation')
        item['verification']=None if bypassed else verdict
        item['verification_status']='bypassed' if bypassed else 'passed' if verdict is True else 'failed' if verdict is False else 'unknown'
        item['verification_reason']=str(reason)
        if verdict is not True:
            if verdict is None and reason=='context_limit_before_verification':
                item['context_truncated']=True; item['reason']='context_limit_before_verification'
            else: item['reason']='not_applicable' if verdict is False else 'validation_unknown'
            continue
        if at_cap:
            item['reason']='injection_cap'; continue
        if not fits([*injected,rule]):
            item['context_truncated']=True; item['reason']='context_limit'; continue
        injected.append(rule); counts[rule.kind]+=1; item['injected']=True; item['reason']='injected'
    return injected,records


class Qwen3VLRuleEmbedder:
    """One frozen official embedding model; history image/trajectory never enter rule vectors."""
    def __init__(self, official_model, instruction: str = 'Retrieve rules applicable to the current visual question.'):
        self.model=official_model
        self.instruction=_paragraph(instruction)

    def _encode(self, item: dict[str, Any]) -> tuple[float, ...]:
        import torch
        vectors=self.model.process([item])
        vector=torch.nn.functional.normalize(vectors.float(),p=2,dim=-1)[0]
        output=tuple(float(x) for x in vector.cpu().tolist())
        if not output or any(not math.isfinite(x) for x in output): raise ValueError('Invalid multimodal embedding')
        return output

    def rule(self, rule_text: str) -> tuple[float, ...]:
        return self._encode({'text':_paragraph(rule_text)})

    def query(self, question: str, mode: str, image_path: str | None = None) -> tuple[float, ...]:
        if mode not in QUERY_MODES: raise ValueError('Invalid query mode')
        item={'text':_paragraph(question),'instruction':self.instruction}
        if mode=='image_text':
            if not image_path or not Path(image_path).is_file(): raise ValueError('Current image required')
            item['image']=image_path
        return self._encode(item)


class OnlineRuleStore:
    """ACID transactions with separate positive and negative rule tables."""
    def __init__(self, path: Path, config_sha256: str):
        if len(config_sha256)!=64 or any(c not in '0123456789abcdef' for c in config_sha256):
            raise ValueError('Invalid immutable rule store configuration')
        self.path=Path(path); self.config_sha256=config_sha256

    def _read(self, connection) -> tuple[list[RuleEntry], list[dict[str, Any]]]:
        events=[]; rules=[]; ids=set()
        for index,cfg,prediction_sha in connection.execute(
                'SELECT sample_index, config_sha256, prediction_sha256 FROM events ORDER BY sample_index'):
            if cfg!=self.config_sha256 or index!=len(events):
                raise ValueError('Rule store configuration or online order mismatch')
            event={'sample_index':index,'config_sha256':cfg,'prediction_sha256':prediction_sha,'rules':[]}
            for kind in KINDS:
                for (payload,) in connection.execute(f'SELECT payload FROM {kind} WHERE sample_index=? ORDER BY rule_id',(index,)):
                    rule=RuleEntry.from_dict(json.loads(payload))
                    if rule.kind!=kind or rule.sample_index!=index or rule.rule_id in ids:
                        raise ValueError('Invalid stored rule source')
                    ids.add(rule.rule_id); rules.append(rule); event['rules'].append(rule.to_dict())
            events.append(event)
        return rules,events

    def load(self) -> tuple[list[RuleEntry], list[dict[str, Any]]]:
        import sqlite3
        if not self.path.exists(): return [],[]
        with sqlite3.connect(str(self.path)) as connection:
            connection.execute('PRAGMA query_only=ON')
            return self._read(connection)

    def verify_against_predictions(self, predictions: Path) -> int:
        _,events=self.load()
        lines=Path(predictions).read_bytes().splitlines() if Path(predictions).exists() else []
        if len(lines)<len(events) or len(lines)>len(events)+1:
            raise ValueError('Rule store and prediction prefix differ')
        for index,event in enumerate(events):
            row=json.loads(lines[index])
            if row.get('sample_index')!=index or row.get('labels_read') is not False:
                raise ValueError('Invalid prediction order or label isolation')
            if hashlib.sha256(lines[index]).hexdigest()!=event['prediction_sha256']:
                raise ValueError('Committed prediction was altered')
        return len(lines)-len(events)

    def commit(self, sample_index: int, predictions: Path, new_rules: Sequence[RuleEntry]) -> None:
        import sqlite3
        self.path.parent.mkdir(parents=True,exist_ok=True)
        lines=Path(predictions).read_bytes().splitlines()
        if len(lines)!=sample_index+1: raise ValueError('Prediction must be committed before the rule transaction')
        prediction=json.loads(lines[-1])
        if prediction.get('sample_index')!=sample_index or prediction.get('labels_read') is not False:
            raise ValueError('Invalid label-free prediction boundary')
        with sqlite3.connect(str(self.path),isolation_level=None) as db:
            db.execute('PRAGMA foreign_keys=ON'); db.execute('BEGIN IMMEDIATE')
            try:
                db.execute('CREATE TABLE IF NOT EXISTS events (sample_index INTEGER PRIMARY KEY, config_sha256 TEXT NOT NULL, prediction_sha256 TEXT NOT NULL)')
                for kind in KINDS:
                    db.execute(f'CREATE TABLE IF NOT EXISTS {kind} (rule_id TEXT PRIMARY KEY, sample_index INTEGER NOT NULL REFERENCES events(sample_index), payload TEXT NOT NULL)')
                rules,events=self._read(db)
                if sample_index!=len(events): raise ValueError('Rule commit must follow online order')
                known={r.rule_id for r in rules}; new_ids=[r.rule_id for r in new_rules]
                if len(set(new_ids))!=len(new_ids) or known.intersection(new_ids) or any(r.sample_index!=sample_index or r.kind not in KINDS for r in new_rules):
                    raise ValueError('Rule transaction has invalid identity or source')
                db.execute('INSERT INTO events VALUES (?,?,?)',(sample_index,self.config_sha256,hashlib.sha256(lines[-1]).hexdigest()))
                for rule in new_rules:
                    payload=json.dumps(rule.to_dict(),ensure_ascii=False,separators=(',',':'))
                    db.execute(f'INSERT INTO {rule.kind} VALUES (?,?,?)',(rule.rule_id,sample_index,payload))
                db.execute('COMMIT')
            except Exception:
                db.execute('ROLLBACK'); raise


def freeze_development_threshold(*, query_mode: str, development_ids: Sequence[str],
                                 evaluation_ids: Sequence[str], calibration_records: Sequence[dict[str, Any]],
                                 identity: dict[str, str], output: Path) -> FrozenThreshold:
    """Choose one frozen threshold by dev F1 against recorded VLM applicability judgments.

    Judgments are model decisions, not gold labels or correctness probabilities.
    Only explicitly judged rule-query pairs enter this calibration. Ties select the
    largest candidate threshold. The artifact must be created before evaluation.
    """
    dev=tuple(development_ids); evaluation=tuple(evaluation_ids)
    if not dev or len(set(dev))!=len(dev) or len(set(evaluation))!=len(evaluation):
        raise ValueError('Development and evaluation IDs must be unique')
    if set(dev).intersection(evaluation): raise ValueError('Development and evaluation samples overlap')
    if query_mode not in QUERY_MODES: raise ValueError('Invalid query mode')
    if not identity or any(not isinstance(k,str) or not isinstance(v,str) or not k or not v for k,v in identity.items()):
        raise ValueError('Calibration requires immutable model and protocol identity')
    pairs=[]
    for item in calibration_records:
        if item.get('sample_id') not in dev: raise ValueError('Calibration record is not from development split')
        if item.get('query_mode')!=query_mode: raise ValueError('Calibration query mode mismatch')
        score=item.get('similarity'); verdict=item.get('vlm_applicable')
        if not isinstance(score,(int,float)) or not math.isfinite(score) or not -1<=score<=1:
            raise ValueError('Invalid calibration similarity')
        if type(verdict) is not bool: raise ValueError('Calibration needs an explicit VLM judgment')
        pairs.append((float(score),verdict))
    if not pairs or not any(v for _,v in pairs) or all(v for _,v in pairs):
        raise ValueError('Calibration needs both applicable and inapplicable judgments')
    candidates=sorted({score for score,_ in pairs})
    def f1(threshold: float) -> float:
        tp=sum(score>=threshold and value for score,value in pairs)
        fp=sum(score>=threshold and not value for score,value in pairs)
        fn=sum(score<threshold and value for score,value in pairs)
        return (2*tp)/(2*tp+fp+fn) if (2*tp+fp+fn) else 0.0
    chosen=max(candidates,key=lambda t:(f1(t),t))
    evidence={'query_mode':query_mode,'development_ids':list(dev),'records':list(calibration_records),
              'objective':'F1 against frozen VLM judgments; tie -> largest threshold',
              'selected_threshold':chosen,'f1':f1(chosen),'identity':identity}
    digest=hashlib.sha256(json.dumps(evidence,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    artifact={'format':'mm-ttcl-dev-threshold-v1','provenance_sha256':digest,'evidence':evidence}
    with Path(output).open('x',encoding='utf-8') as f:
        json.dump(artifact,f,ensure_ascii=False,indent=2); f.write('\n')
    return FrozenThreshold(chosen,query_mode,dev,digest,tuple(sorted(identity.items())))


def load_frozen_threshold(path: Path) -> FrozenThreshold:
    obj=json.loads(Path(path).read_text(encoding='utf-8'))
    evidence=obj['evidence']; digest=hashlib.sha256(json.dumps(evidence,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    if obj.get('format')!='mm-ttcl-dev-threshold-v1' or obj.get('provenance_sha256')!=digest:
        raise ValueError('Threshold artifact is invalid or changed')
    return FrozenThreshold(evidence['selected_threshold'],evidence['query_mode'],tuple(evidence['development_ids']),digest,tuple(sorted(evidence['identity'].items())))
