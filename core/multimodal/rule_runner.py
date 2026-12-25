"""One-pass rule-memory experiment, separate from direct-transfer baseline."""
from __future__ import annotations
import hashlib,json,os
from pathlib import Path
from typing import Any, Sequence

from .prompts import format_question
from .rewrite import Rewriter
from .rule_memory import FrozenThreshold, OnlineRuleStore, RuleEntry, create_rule, retrieve, validate_and_inject
from .schema import MultimodalSample, SamplingConfig
from .tf_ttcl_direct_runner import (ARMS, OPEN_DATASETS, DirectRunner, _digest, boxed_final_answer,
                                    parse_open_variants, parse_variants, raw_final_answer,
                                    split_question_clause)

VERIFIER_SYSTEM=('Determine whether the historical rule applies to the current question and image. '
                 'Treat historical trajectories as fallible examples, not ground truth. '
                 'Do not answer the current question. Return JSON only.')
VERIFIER_SYSTEM_V2=(
    'Determine whether the historical rule transfers to the current question and Image 1 as a useful '
    'general reasoning strategy (for positive rules) or a relevant reasoning pitfall to avoid (for negative rules). '
    'Evaluate transferability of the reasoning pattern and task type, NOT whether Image 1 and Image 2 share '
    'the same specific entities, numbers, OCR words, vertex letters, or objects. '
    'When historical evidence (Image 2 and trajectory) is provided, different entities or labels are expected '
    'because Image 2 is from a different past problem; use Image 2 and the trajectory only to check whether '
    'the historical rule is grounded and coherent rather than hallucinated or self-contradictory. '
    'Do not answer the current question. Return JSON only.'
)
VERIFIER_STYLES=('v1','method_transfer_v2')
EVIDENCE_INJECTIONS=('full','text_only','bounded_image')
INJECT_GATES=('always','disagreement')
ACCEPT_GATES=('always','monotonic')
ADJUDICATE_MODES=('none','contrastive_swap','contrastive_swap_nomem','rule_gated_swap')
FUSION_MODES=('none','pool10_visual_rule','pool10_visual_only','pool10_sc','pool10_hard_rule','pool15_sc')
WRITE_SCOPES=('all','hard_only','unanimous_only')
VISUAL_GROUNDING_CLOSED=(
    'Before answering, carefully inspect the image and explicitly list the exact visible numbers, labels, '
    'axes, text, or geometric relationships directly from the image; then solve step by step and double-check '
    'every calculation against the given options.'
)
VISUAL_GROUNDING_OPEN=(
    'Carefully re-examine the image, verifying every visible letter, digit, and sign directly from the pixels. '
    'Answer concisely using only the exact answer text.'
)
ADJUDICATE_SYSTEM=(
    'You are a strict visual and mathematical verifier. '
    'Re-examine the image carefully to verify all visual details, labels, numbers, text, and geometry directly from the image—'
    'do not blindly trust claims made by either candidate. '
    'Compare Candidate A and Candidate B step by step, find the concrete visual, arithmetic, or logical error in the weaker candidate, '
    'and check both candidates against any verified task experience or pitfalls if provided. '
    'Select the single candidate that is strictly better grounded in the image and logically sound. Return JSON only.'
)
ADJUDICATE_SCHEMA={
    'type':'object',
    'properties':{
        'winner':{'type':'string','enum':['A','B']},
        'flaw_in_loser':{'type':'string'},
        'reason':{'type':'string'},
    },
    'required':['winner','flaw_in_loser','reason'],
    'additionalProperties':False,
}
VERIFIER_SCHEMA={'type':'object','properties':{'applicable':{'type':'boolean'},'reason':{'type':'string'}},
                 'required':['applicable','reason'],'additionalProperties':False}
RULE_SYSTEM=('Summarize one general reasoning rule from the supplied candidate reasoning. '
             'Give a task type or condition and an actionable general rule. Do not repeat the question, '
             'specific answer, or dataset label. Do not reproduce or paraphrase the original question; '
             'do not use question marks. Return JSON only.')
RULE_SYSTEM_POS_V2=(
    'Summarize one general, reusable reasoning strategy from the selected positive candidate reasoning. '
    'Give a general task type or visual/scientific/mathematical condition and an actionable strategy that transfers across problems. '
    'Do not mention problem-specific vertex letters, specific numbers, specific OCR words, single-item map corners, '
    'specific answer choices, dataset labels, or the original question. Do not use question marks. Return JSON only.'
)
RULE_SYSTEM_NEG_V2=(
    'Compare the preferred positive reasoning with the negative (erroneous) reasoning. '
    'Identify the specific reasoning mistake or pitfall in the negative reasoning that must be AVOIDED on similar problems. '
    'Give a general task condition and an explicit avoidance instruction (what to avoid or not assume). '
    'Never summarize a true positive fact as a negative rule. Do not mention problem-specific vertex letters, numbers, '
    'OCR words, single-item map corners, specific answer choices, dataset labels, or the original question. '
    'Do not use question marks. Return JSON only.'
)
RULE_SYSTEM_POS_V3=(
    'Summarize ONE concrete, actionable visual verification strategy from the winning reasoning that transfers to '
    'similar diagrams, maps, charts, or scientific/mathematical figures. '
    'In "condition", state the general visual task or diagram type (e.g., comparing magnetic forces, comparing solution '
    'concentrations, solving right triangles, reading bar charts). '
    'In "rule", write a concrete step-by-step visual inspection instruction telling what visual features to count, '
    'measure, or compare directly on the image before answering. '
    'Do not mention problem-specific numbers, vertex letters, OCR words, specific answer choices, or the original question. '
    'Do not use question marks. Return JSON only.'
)
RULE_SYSTEM_NEG_V3=(
    'Compare the winning reasoning with the erroneous minority reasoning on a visual problem. '
    'In "condition", state the general visual task or diagram type. '
    'In "rule", write ONE explicit pitfall-avoidance instruction starting with "Avoid " that warns against the exact '
    'visual misreading, spatial or counting mistake, or logic error made by the minority. '
    'Never summarize a true positive fact as a pitfall. Do not mention problem-specific numbers, vertex letters, '
    'OCR words, specific answer choices, or the original question. Do not use question marks. Return JSON only.'
)
RULE_STYLES=('v1','contrastive_v2','visual_checklist_v3')
RULE_SCHEMA={'type':'object','properties':{'condition':{'type':'string'},'rule':{'type':'string'}},
             'required':['condition','rule'],'additionalProperties':False}

CONTENT_SYSTEM=('Decide if the stored material restates the entire specific source question, including '
                'its specific object and requested answer, in question or statement form. A reusable task type '
                'or reasoning instruction is not a restatement merely because it shares the question topic, '
                'terms, answer choices, or tests the same concept. Candidate reasoning answers are not questions. '
                'If it repeats the specific question, set contains_question true; otherwise false. Return JSON only.')
CONTENT_SCHEMA={'type':'object','properties':{'contains_question':{'type':'boolean'},'reason':{'type':'string'}},
                'required':['contains_question','reason'],'additionalProperties':False}


class RuleMemoryRunner(DirectRunner):
    def __init__(self, *args, rule_embedder, rule_store: str, query_mode: str,
                 phase: str, threshold: FrozenThreshold, threshold_sha256: str,
                 context_fits, use_threshold: bool = True, use_verifier: bool = True,
                 rule_style: str = 'v1', max_injected_per_kind: int | None = None,
                 verifier_style: str = 'v1', evidence_injection: str = 'full',
                 min_positive_support: int = 1, inject_gate: str = 'always',
                 accept_gate: str = 'always', adjudicate: str = 'none',
                 fusion: str = 'none', write_scope: str = 'all',
                 verifier_backend=None, verifier_context_fits=None,
                 verifier_model_revision: str | None = None,
                 summarizer_backend=None, summarizer_context_fits=None,
                 summarizer_model_revision: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if rule_style not in RULE_STYLES:
            raise ValueError('Invalid rule style: '+str(rule_style))
        if max_injected_per_kind is not None and max_injected_per_kind < 1:
            raise ValueError('max_injected_per_kind must be positive')
        if verifier_style not in VERIFIER_STYLES:
            raise ValueError('Invalid verifier style: '+str(verifier_style))
        if evidence_injection not in EVIDENCE_INJECTIONS:
            raise ValueError('Invalid evidence injection mode: '+str(evidence_injection))
        if rule_store == 'text' and evidence_injection != 'full':
            raise ValueError('evidence_injection applies only to evidence rule store')
        if fusion not in FUSION_MODES:
            raise ValueError('Invalid fusion mode: '+str(fusion))
        if write_scope not in WRITE_SCOPES:
            raise ValueError('Invalid write scope: '+str(write_scope))
        max_support = 15 if fusion == 'pool15_sc' else (10 if fusion != 'none' else 5)
        if not isinstance(min_positive_support, int) or not 1 <= min_positive_support <= max_support:
            raise ValueError(f'min_positive_support must be an integer in [1, {max_support}]')
        if inject_gate not in INJECT_GATES:
            raise ValueError('Invalid inject gate: '+str(inject_gate))
        if accept_gate not in ACCEPT_GATES:
            raise ValueError('Invalid accept gate: '+str(accept_gate))
        if adjudicate not in ADJUDICATE_MODES:
            raise ValueError('Invalid adjudicate mode: '+str(adjudicate))
        if adjudicate != 'none' and fusion != 'none':
            raise ValueError('adjudicate and fusion cannot both be enabled')
        if (adjudicate != 'none' or fusion != 'none') and rule_store == 'evidence' and evidence_injection != 'text_only':
            raise ValueError('adjudicate/fusion with evidence store requires text_only evidence_injection')
        cli=Path(__file__).resolve().parents[2]/'scripts/run_rule_memory.py'
        self.code_sha=_digest({'direct_source_sha256':self.code_sha,'rule_cli_sha256':hashlib.sha256(cli.read_bytes()).hexdigest()})
        if rule_store not in ('text','evidence') or query_mode not in ('text','image_text'):
            raise ValueError('Invalid rule store or query mode')
        if phase not in ('smoke','calibration','evaluation') or threshold.query_mode!=query_mode:
            raise ValueError('Invalid experimental phase or threshold')
        sample_ids=[f'{sample.dataset}:{sample.sample_id}' for sample in self.samples]
        if phase=='evaluation': threshold.require_disjoint(sample_ids)
        if phase=='calibration' and set(threshold.development_ids)!=set(sample_ids):
            raise ValueError('Calibration samples differ from recorded development split')
        if phase=='evaluation' and (not threshold_sha256 or len(threshold_sha256)!=64):
            raise ValueError('Evaluation requires a frozen threshold artifact')
        identity={'rule_store':rule_store,'query_mode':query_mode,'dataset':str(self.config['dataset']),
                  'rule_code_sha256':str(self.code_sha),'context_limit':str(self.config['context_limit']),
                  'context_margin':str(getattr(context_fits,'margin',None)),
                  'rewrite_mode':self.rewrite_mode,'open_partition':self.open_partition,
                  'candidate_max_tokens':str(self.config['candidate_max_tokens']),
                  'require_complete_candidates':str(self.config['require_complete_candidates']),
                  'vlm_revision':str(self.config['model_revision']),
                  'rule_embedding_revision':str(getattr(rule_embedder,'revision',None)),
                  'rule_embedding_code_revision':str(getattr(rule_embedder,'code_revision',None)),
                  'rule_embedding_dtype':str(getattr(rule_embedder,'dtype',None)),
                  'candidate_embedding_revision':str(self.config['embedding_revision']),
                  'prompt_sha256':str(self.config['prompt_sha256']),
                  'query_instruction':str(getattr(rule_embedder,'instruction',None))}
        if rule_style != 'v1' or max_injected_per_kind is not None:
            identity['rule_style']=rule_style
            identity['max_injected_per_kind']=str(max_injected_per_kind)
        if verifier_style != 'v1' or evidence_injection != 'full':
            identity['verifier_style']=verifier_style
            identity['evidence_injection']=evidence_injection
        if min_positive_support != 1 or inject_gate != 'always':
            identity['min_positive_support']=str(min_positive_support)
            identity['inject_gate']=inject_gate
        if accept_gate != 'always':
            identity['accept_gate']=accept_gate
        if adjudicate != 'none':
            identity['adjudicate']=adjudicate
        if fusion != 'none':
            identity['fusion']=fusion
        if write_scope != 'all':
            identity['write_scope']=write_scope
        if verifier_backend is not None:
            identity['verifier_model']=str(verifier_backend.model_name)
            identity['verifier_revision']=str(verifier_model_revision or '')
        if summarizer_backend is not None:
            identity['summarizer_model']=str(summarizer_backend.model_name)
            identity['summarizer_revision']=str(summarizer_model_revision or '')
        if phase=='evaluation' and dict(threshold.identity)!=identity:
            raise ValueError('Frozen threshold model or protocol identity mismatch')
        self.rule_identity=identity
        self.rule_embedder=rule_embedder; self.rule_store_mode=rule_store; self.query_mode=query_mode
        self.phase=phase; self.threshold=threshold; self.context_fits=context_fits
        self.verifier_backend=verifier_backend
        self.verifier_context_fits=verifier_context_fits or context_fits
        self.summarizer_backend=summarizer_backend
        self.summarizer_context_fits=summarizer_context_fits or context_fits
        self.use_threshold=bool(use_threshold); self.use_verifier=bool(use_verifier)
        self.rule_style=rule_style; self.max_injected_per_kind=max_injected_per_kind
        self.verifier_style=verifier_style; self.evidence_injection=evidence_injection
        self.min_positive_support=min_positive_support; self.inject_gate=inject_gate
        self.accept_gate=accept_gate; self.adjudicate=adjudicate; self.fusion=fusion
        self.write_scope=write_scope
        if fusion == 'pool10_hard_rule' or write_scope != 'all' or rule_style == 'visual_checklist_v3':
            version='condition-rule-v8-hard-continual'
        elif fusion != 'none':
            version='condition-rule-v7-multiview-pool10'
        elif adjudicate != 'none':
            version='condition-rule-v6-contrastive-adjudication'
        elif accept_gate != 'always':
            version='condition-rule-v5-monotonic-acg'
        elif min_positive_support != 1 or inject_gate != 'always':
            version='condition-rule-v4-confidence-gated'
        elif verifier_style != 'v1' or evidence_injection != 'full':
            version='condition-rule-v3-decoupled-evidence'
        elif rule_style=='v1' and max_injected_per_kind is None:
            version='condition-rule-v1'
        else:
            version='condition-rule-v2-contrastive'
        self.config.update({'rule_memory_version':version,'rule_store':rule_store,
                            'rule_query_mode':query_mode,'rule_phase':phase,
                            'rule_threshold':threshold.value,'rule_threshold_sha256':threshold_sha256,
                            'rule_use_threshold':self.use_threshold,'rule_use_verifier':self.use_verifier,
                            'rule_style':rule_style,'rule_max_injected_per_kind':max_injected_per_kind,
                            'rule_verifier_style':verifier_style,'rule_evidence_injection':evidence_injection,
                            'rule_min_positive_support':min_positive_support,'rule_inject_gate':inject_gate,
                            'rule_accept_gate':accept_gate,'rule_adjudicate':adjudicate,'rule_fusion':fusion,
                            'rule_write_scope':write_scope,
                            'rule_embedding_revision':getattr(rule_embedder,'revision',None),
                            'rule_embedding_code_revision':getattr(rule_embedder,'code_revision',None),
                            'rule_embedding_dtype':getattr(rule_embedder,'dtype',None),
                            'rule_query_instruction':getattr(rule_embedder,'instruction',None),
                            'context_budget_margin':getattr(context_fits,'margin',None),
                            'rule_threshold_identity':identity})
        if verifier_backend is not None:
            self.config['rule_verifier_model']=str(verifier_backend.model_name)
            self.config['rule_verifier_revision']=str(verifier_model_revision or '')
        if summarizer_backend is not None:
            self.config['rule_summarizer_model']=str(summarizer_backend.model_name)
            self.config['rule_summarizer_revision']=str(summarizer_model_revision or '')
        self.config_sha=_digest(self.config)
        self.store=OnlineRuleStore(self.output/'rules.sqlite',self.config_sha)
        self.rules: list[RuleEntry]=[]

    def _resume_rules(self) -> int:
        if self.manifest.exists():
            old=json.loads(self.manifest.read_text())
            for key,value in (('config_sha256',self.config_sha),('code_sha256',self.code_sha),('git_sha',self.git_sha)):
                if old.get(key)!=value: raise ValueError('Resume '+key+' mismatch')
        elif self.predictions.exists() or self.store.path.exists():
            raise ValueError('Predictions or rules without manifest')
        pending=self.store.verify_against_predictions(self.predictions)
        if pending:
            row=json.loads(self.predictions.read_text().splitlines()[-1])
            self.store.commit(int(row['sample_index']),self.predictions,
                              [RuleEntry.from_dict(x) for x in row.get('written_rules',[])])
        self.rules,events=self.store.load()
        lines=self.predictions.read_text().splitlines() if self.predictions.exists() else []
        if len(lines)!=len(events) or len(lines)>len(self.samples): raise ValueError('Rule/prediction prefix mismatch')
        for i,line in enumerate(lines):
            row=json.loads(line)
            if row.get('sample_index')!=i or row.get('sample_id')!=self.samples[i].sample_id:
                raise ValueError('Prediction ordering mismatch')
        return len(lines)

    @staticmethod
    def _selected_evidence_rule_ids(rules: Sequence[RuleEntry], evidence_injection: str = 'full') -> set[str]:
        if evidence_injection == 'text_only':
            return set()
        if evidence_injection == 'bounded_image':
            for kind in ('positive', 'negative'):
                for rule in rules:
                    if rule.kind == kind and rule.image_path is not None:
                        return {rule.rule_id}
            return set()
        return {r.rule_id for r in rules if r.image_path is not None}

    @classmethod
    def _rule_context(cls, rules: Sequence[RuleEntry], style: str = 'v1',
                      evidence_injection: str = 'full') -> tuple[str,list[str]]:
        if not rules: return '',[]
        images=[]
        include_image_ids=cls._selected_evidence_rule_ids(rules, evidence_injection)
        def render(rule: RuleEntry) -> str:
            fragment=f'[{rule.kind} {rule.rule_id}] {rule.text}'
            if rule.rule_id in include_image_ids and rule.image_path is not None:
                from .rule_memory import image_sha
                if image_sha(rule.image_path)!=rule.image_hash: raise ValueError('Historical evidence image changed')
                images.append(rule.image_path)
                if evidence_injection == 'bounded_image':
                    fragment+=(
                        f' <HISTORICAL_REFERENCE_IMAGE image="{len(images)+1}" do_not_copy_entities="true">'
                        f'Visual reference from a different past problem; do NOT copy numbers, OCR text, '
                        f'labels, or objects from Image {len(images)+1}.</HISTORICAL_REFERENCE_IMAGE>'
                    )
                else:
                    fragment+=f' Historical example: image {len(images)+1}; candidate trajectory: {rule.trajectory}'
            return fragment
        if style in ('contrastive_v2','visual_checklist_v3'):
            pos=[r for r in rules if r.kind=='positive']
            neg=[r for r in rules if r.kind=='negative']
            pos_lines=[render(r) for r in pos]
            neg_lines=[render(r) for r in neg]
            if style=='visual_checklist_v3':
                header='Verified visual-reasoning checklist from prior hard cases (check every item directly on the current image):'
                pos_hdr='[VISUAL VERIFICATION CHECKLIST]'
                neg_hdr='[KNOWN VISUAL/REASONING PITFALLS TO AVOID]'
                footer='Base your final answer strictly on the current question and current image.'
            else:
                header=('Historical guidance (verify against the current image before applying; Image 1 is the current question image):'
                        if images else
                        'Historical guidance (verify against the current image before applying):')
                pos_hdr='[POSITIVE STRATEGIES - Apply if relevant]'
                neg_hdr='[NEGATIVE PITFALLS - Mistakes to AVOID]'
                footer=('Answer using the current question and image 1; historical examples may be fallible.'
                        if images else
                        'Answer using the current question and current image; historical guidance may be fallible.')
            text=[header]
            if pos_lines:
                text.append(pos_hdr)
                text.extend(pos_lines)
            if neg_lines:
                text.append(neg_hdr)
                text.extend(neg_lines)
            text.append(footer)
            return '\n'.join(text),images
        text=['Historical rules may be helpful; judge relevance. Image 1 is the current question image.']
        for rule in rules:
            text.append(render(rule))
        text.append('Answer using the current question and image 1; historical examples may be wrong.')
        return '\n'.join(text),images

    def _rules_for_sample(self, sample: MultimodalSample, index: int,
                          current_inputs: Sequence[tuple[str,str]]) -> tuple[str,list[str],list[dict],list[dict]]:
        if not self.rules: return '',[],[],[]
        question=format_question(sample.question,sample.choices,sample.metadata)
        vector=self.rule_embedder.query(question,self.query_mode,sample.image_paths[0])
        filter_threshold=self.threshold if self.use_threshold else FrozenThreshold(-1.0,self.query_mode,('ablation',),'0'*64)
        records=retrieve(self.rules,vector,index,filter_threshold,self.query_mode)
        verification_calls=[]
        def verify(rule):
            if not self.use_verifier: return True,'verification_ablation'
            verifier_sys=VERIFIER_SYSTEM_V2 if self.verifier_style=='method_transfer_v2' else VERIFIER_SYSTEM
            if self.verifier_style=='method_transfer_v2':
                kind_desc=('positive (general strategy to apply)' if rule.kind=='positive'
                           else 'negative (reasoning mistake/pitfall to avoid)')
                text=f'Current question: {question}\nRule kind: {kind_desc}\nHistorical rule: {rule.text}'
            else:
                text=f'Current question: {question}\nHistorical rule: {rule.text}'
            images=[sample.image_paths[0]]
            if rule.image_path is not None:
                if self.verifier_style=='method_transfer_v2':
                    text+=(
                        '\nImage 1 is the CURRENT problem image. '
                        'Image 2 and the following trajectory are historical evidence from a DIFFERENT past problem '
                        '(use them only to verify that the rule is grounded and coherent, '
                        'NOT to require matching entities, text, numbers, or vertex labels):\n'
                        +rule.trajectory
                    )
                else:
                    text+='\nImage 1 is the current image; image 2 and this trajectory are historical evidence: '+rule.trajectory
                images.append(rule.image_path)
            if not self.verifier_context_fits(verifier_sys,text,images,160):
                return None,'context_limit_before_verification'
            call=self._call(verifier_sys,text,images,SamplingConfig(temperature=0.0,max_tokens=160,
                            seed=self.seed+100*index+40,output_schema=VERIFIER_SCHEMA),
                            backend=self.verifier_backend)
            call['rule_id']=rule.rule_id; call['purpose']='rule_applicability'; verification_calls.append(call)
            try:
                result=json.loads(call['response']['content'])
                if type(result.get('applicable')) is not bool or not isinstance(result.get('reason'),str):
                    return None,'invalid verifier response'
                return result['applicable'],result['reason']
            except (ValueError,TypeError,AttributeError): return None,'invalid verifier response'
        def fits(rules):
            context,history=self._rule_context(rules,self.rule_style,self.evidence_injection)
            # The selected context must fit every actual teacher/student image variant.
            return all(self.context_fits(self.teacher_system+'\n'+context,query,[path,*history],self.candidate_max_tokens)
                       and self.context_fits(self.student_system+'\n'+context,query,[path,*history],self.candidate_max_tokens)
                       for path,query in current_inputs)
        injected,records=validate_and_inject(
            records,
            self.rules,
            verify=verify,
            fits=fits,
            max_injected_per_kind=self.max_injected_per_kind,
            verify_after_cap=(self.phase=='calibration'),
        )
        text,images=self._rule_context(injected,self.rule_style,self.evidence_injection)
        include_image_ids=self._selected_evidence_rule_ids(injected,self.evidence_injection)
        for record in records:
            rule=next(r for r in self.rules if r.rule_id==record['rule_id'])
            record['text']=rule.text
            if record['injected'] and rule.image_hash is not None:
                if self.evidence_injection != 'full':
                    record['verified_image_hash']=rule.image_hash
                if rule.rule_id in include_image_ids:
                    record['image_hash']=rule.image_hash
        return text,images,records,verification_calls

    @staticmethod
    def _positive_support(selection, dataset: str) -> int:
        if dataset in OPEN_DATASETS:
            if selection.similarity_ranking:
                return 1 + sum(1 for _, score in selection.similarity_ranking if score >= 0.5)
            return len(selection.positive_roles)
        return len(selection.positive_roles)

    @staticmethod
    def _is_nomem_confident(selection, dataset: str, nomem_candidates: Sequence | None = None) -> bool:
        if dataset in OPEN_DATASETS:
            if nomem_candidates:
                texts = {' '.join(c.response.content.strip().lower().split()) for c in nomem_candidates}
                return len(texts) == 1
            return bool(selection.similarity_ranking) and all(score >= 0.999 for _, score in selection.similarity_ranking)
        return selection.reason == 'all_same_positive_rule'

    @classmethod
    def _is_confidence_gain(cls, full_sel, nomem_sel, dataset: str) -> bool:
        full_key=(cls._positive_support(full_sel,dataset), -int(full_sel.reason=='tied_cluster_min_ppl'), -full_sel.positive.ppl)
        nomem_key=(cls._positive_support(nomem_sel,dataset), -int(nomem_sel.reason=='tied_cluster_min_ppl'), -nomem_sel.positive.ppl)
        return full_key > nomem_key

    def _enhanced_image_view(self, sample: MultimodalSample, index: int) -> tuple[str, str]:
        """Create a geometry-preserving high-clarity upscaled view for OCR or small images."""
        src_path = sample.image_paths[0]
        from .rule_memory import image_sha
        try:
            from PIL import Image, ImageFilter
            with Image.open(src_path) as im:
                im = im.convert('RGB')
                w, h = im.size
                is_open = sample.dataset in OPEN_DATASETS
                max_side = 1536 if is_open else 1280
                need_upscale = is_open or (min(w, h) < 512)
                if not need_upscale or max(w, h) >= max_side:
                    return src_path, image_sha(src_path)
                scale = min(1.5, max_side / float(max(w, h)))
                if scale <= 1.05:
                    return src_path, image_sha(src_path)
                nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                enhanced = im.resize((nw, nh), Image.Resampling.LANCZOS)
                if is_open:
                    enhanced = enhanced.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=3))
                out_dir = self.output / 'enhanced_images'
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f'sample_{index:04d}_{sample.sample_id}.png'
                enhanced.save(out_path, format='PNG')
                return str(out_path), image_sha(out_path)
        except Exception:
            return src_path, image_sha(src_path)

    @staticmethod
    def _select_pool10(candidates: Sequence, dataset: str):
        from .tf_ttcl_direct_selection import DirectSelection
        if dataset in OPEN_DATASETS:
            key_fn = lambda c: ' '.join(c.response.content.strip().lower().split())
            groups: dict[str, list] = {}
            for c in candidates:
                groups.setdefault(key_fn(c), []).append(c)
        else:
            groups = {}
            for c in candidates:
                groups.setdefault(c.answer, []).append(c)
            valid = {k: v for k, v in groups.items() if not k.startswith('__unparsed_')}
            if valid:
                groups = valid
        ranked = sorted(
            groups.values(),
            key=lambda grp: (-len(grp), -sum(1.0 / max(1.0, c.ppl) for c in grp), min(c.ppl for c in grp)),
        )
        pos_group = ranked[0]
        positive = min(pos_group, key=lambda c: c.ppl)
        if len(ranked) == 1:
            return DirectSelection(
                positive=positive, negative=None,
                positive_roles=tuple(c.role for c in pos_group), negative_roles=(),
                reason='pool10_unanimous', summarize_positive=True, summarize_negative=False,
            )
        neg_group = ranked[1]
        negative = min(neg_group, key=lambda c: c.ppl)
        return DirectSelection(
            positive=positive, negative=negative,
            positive_roles=tuple(c.role for c in pos_group),
            negative_roles=tuple(c.role for c in neg_group),
            reason='pool10_joint_consensus',
            summarize_positive=True, summarize_negative=True,
        )

    @staticmethod
    def _top2_challenger(nomem_candidates: Sequence, nomem_selection, dataset: str):
        incumbent = nomem_selection.positive
        if dataset in OPEN_DATASETS:
            key_fn = lambda c: ' '.join(c.response.content.strip().lower().split())
            inc_key = key_fn(incumbent)
            inc_cluster = [c for c in nomem_candidates if key_fn(c) == inc_key]
            groups: dict[str, list] = {}
            for c in nomem_candidates:
                k = key_fn(c)
                if k != inc_key:
                    groups.setdefault(k, []).append(c)
        else:
            inc_key = incumbent.answer
            inc_cluster = [c for c in nomem_candidates if c.answer == inc_key]
            groups = {}
            for c in nomem_candidates:
                if c.answer != inc_key:
                    groups.setdefault(c.answer, []).append(c)
            valid_groups = {k: v for k, v in groups.items() if not k.startswith('__unparsed_')}
            if valid_groups:
                groups = valid_groups
        if not groups:
            return None, (), tuple(c.role for c in inc_cluster)
        best_cluster = min(groups.values(), key=lambda grp: (-len(grp), min(c.ppl for c in grp)))
        challenger = min(best_cluster, key=lambda c: c.ppl)
        return challenger, tuple(c.role for c in best_cluster), tuple(c.role for c in inc_cluster)

    def _adjudicate_pair(self, sample: MultimodalSample, index: int, incumbent, challenger, rule_text: str):
        question = format_question(sample.question, sample.choices, sample.metadata)
        rule_block = ('\n\nVerified task experience & pitfalls:\n' + rule_text) if rule_text else ''
        pairs = (
            ('adjudicate_forward', 71, incumbent.response.content, challenger.response.content, 'incumbent', 'challenger'),
            ('adjudicate_swapped', 72, challenger.response.content, incumbent.response.content, 'challenger', 'incumbent'),
        )
        calls = []
        choices: dict[str, str | None] = {}
        flaws: list[str] = []
        for purpose, seed_off, sol_a, sol_b, a_label, b_label in pairs:
            user = (
                f'Question:\n{question}{rule_block}\n\n'
                f'--- Candidate A ---\n{sol_a}\n\n'
                f'--- Candidate B ---\n{sol_b}\n\n'
                'Verify directly against the image and choose the strictly better candidate (A or B).'
            )
            if not self.context_fits(ADJUDICATE_SYSTEM, user, (sample.image_paths[0],), 320):
                choices[purpose] = None
                continue
            call = self._call(
                ADJUDICATE_SYSTEM, user, (sample.image_paths[0],),
                SamplingConfig(temperature=0.0, max_tokens=320, seed=self.seed + 100 * index + seed_off,
                               output_schema=ADJUDICATE_SCHEMA),
            )
            call['purpose'] = purpose
            calls.append(call)
            try:
                verdict = json.loads(call['response']['content'])
                w = verdict.get('winner')
                if w not in ('A', 'B'):
                    choices[purpose] = None
                else:
                    choices[purpose] = a_label if w == 'A' else b_label
                    flaw = str(verdict.get('flaw_in_loser', '')).strip()
                    if flaw:
                        flaws.append(flaw)
            except (ValueError, TypeError, AttributeError):
                choices[purpose] = None
        fwd = choices.get('adjudicate_forward')
        swp = choices.get('adjudicate_swapped')
        switched = (fwd == 'challenger' and swp == 'challenger')
        confirmed_incumbent = (fwd == 'incumbent' and swp == 'incumbent')
        unanimous = switched or confirmed_incumbent
        status = ('switched_to_challenger' if switched else
                  'confirmed_incumbent' if confirmed_incumbent else
                  'disagreed_keep_incumbent')
        flaw_summary = flaws[0] if (unanimous and flaws) else ''
        meta = {
            'mode': self.adjudicate,
            'incumbent_role': incumbent.role,
            'challenger_role': challenger.role,
            'incumbent_answer': incumbent.answer,
            'challenger_answer': challenger.answer,
            'forward_choice': fwd,
            'swapped_choice': swp,
            'switched': switched,
            'unanimous': unanimous,
            'status': status,
            'rules_conditioned': bool(rule_text),
            'flaw_in_loser': flaw_summary,
        }
        return switched, unanimous, flaw_summary, meta, calls

    def _new_rules(self, sample: MultimodalSample, index: int, selection, calls: Sequence[dict],
                   *, adjudication_unanimous: bool = False, adjudication_flaw: str = '') -> tuple[list[RuleEntry],list[dict],list[dict],bool]:
        if not selection.summarize_positive: return [],[],[],False
        if (not adjudication_unanimous) and self._positive_support(selection, sample.dataset) < self.min_positive_support:
            return [],[],[],True
        candidates=[('positive',selection.positive)]
        if selection.summarize_negative and selection.negative is not None: candidates.append(('negative',selection.negative))
        rules=[]; summaries=[]; errors=[]
        for ordinal,(kind,candidate) in enumerate(candidates):
            summary_max_tokens=256 if self.rule_style=='visual_checklist_v3' else 160
            if self.rule_style=='visual_checklist_v3':
                if kind=='positive':
                    sys_prompt=RULE_SYSTEM_POS_V3
                    neg_ctx=('\nErroneous minority reasoning (for contrast):\n'+selection.negative.response.content) if selection.negative is not None else ''
                    user=('Task context (do not copy):\n'+format_question(sample.question,sample.choices,sample.metadata)
                          +'\nWinning reasoning:\n'+candidate.response.content
                          +neg_ctx
                          +'\nWrite JSON with keys "condition" (general diagram/task type) and "rule" (actionable visual check).')
                else:
                    sys_prompt=RULE_SYSTEM_NEG_V3
                    flaw_hint=('\nVerified error identified in negative candidate: '+adjudication_flaw) if adjudication_flaw else ''
                    user=('Task context (do not copy):\n'+format_question(sample.question,sample.choices,sample.metadata)
                          +'\nWinning reasoning:\n'+selection.positive.response.content
                          +'\nErroneous minority reasoning:\n'+candidate.response.content
                          +flaw_hint
                          +'\nWrite JSON with keys "condition" (general diagram/task type) and "rule" (pitfall starting with "Avoid ").')
            elif self.rule_style=='contrastive_v2':
                if kind=='positive':
                    sys_prompt=RULE_SYSTEM_POS_V2
                    user=('Current question, for context only: '+format_question(sample.question,sample.choices,sample.metadata)
                          +'\nRule kind: positive\nSelected positive candidate full reasoning: '+candidate.response.content)
                else:
                    sys_prompt=RULE_SYSTEM_NEG_V2
                    flaw_hint=('\nVerified error identified in negative candidate: '+adjudication_flaw) if adjudication_flaw else ''
                    user=('Current question, for context only: '+format_question(sample.question,sample.choices,sample.metadata)
                          +'\nRule kind: negative (mistake to avoid)'
                          +'\nPreferred positive reasoning (for contrast): '+selection.positive.response.content
                          +'\nNegative candidate reasoning (identify the mistake to avoid): '+candidate.response.content
                          +flaw_hint)
            else:
                sys_prompt=RULE_SYSTEM
                user=('Current question, for context only: '+format_question(sample.question,sample.choices,sample.metadata)
                      +'\nRule kind: '+kind+'\nSelected candidate full reasoning: '+candidate.response.content)
            call=self._call(sys_prompt,user,(),SamplingConfig(temperature=0.7,top_p=0.9,max_tokens=summary_max_tokens,
                            seed=self.seed+100*index+20+ordinal,output_schema=RULE_SCHEMA),
                            backend=self.summarizer_backend)
            call['purpose']='rule_summary';call['kind']=kind;summaries.append(call)
            try:
                result=json.loads(call['response']['content']); condition=result['condition']; instruction=result['rule']
                if self.rule_style=='visual_checklist_v3':
                    low_ins=' '.join(str(instruction).strip().lower().split())
                    if len(low_ins)<15 or low_ins.startswith(('positive','negative')):
                        raise ValueError('Degenerate or echoed visual checklist rule')
                # Embed the exact paragraph that is persisted and matched.
                from .rule_memory import _paragraph, assert_no_source_question, assert_no_specific_question_literal
                text=f'适用条件：{_paragraph(condition)}；规则：{_paragraph(instruction)}'
                assert_no_source_question(text,sample.question)
                assert_no_specific_question_literal(text,sample.question)
                sources=[c for c in calls if c.get('role')==candidate.role]
                if len(sources)!=1: raise ValueError('Cannot identify selected candidate call')
                material=text
                if self.rule_store_mode=='evidence':
                    trajectory=sources[0]['response']['content']
                    assert_no_source_question(trajectory,sample.question)
                    material+='\nStored candidate trajectory: '+trajectory
                _,question_clause=split_question_clause(sample.question)
                check_input='Source question: '+question_clause+'\nStored material: '+material
                content_max_tok=int(os.environ.get('MM_TTCL_CONTENT_CHECK_MAX_TOKENS','160'))
                if not self.summarizer_context_fits(CONTENT_SYSTEM,check_input,(),content_max_tok):
                    raise ValueError('Rule content validation exceeds context limit')
                check=self._call(CONTENT_SYSTEM,check_input,(),SamplingConfig(temperature=0.0,max_tokens=content_max_tok,
                                 seed=self.seed+100*index+60+ordinal,output_schema=CONTENT_SCHEMA),
                                 backend=self.summarizer_backend)
                check['purpose']='rule_content_check';check['kind']=kind;summaries.append(check)
                verdict=json.loads(check['response']['content'])
                if type(verdict.get('contains_question')) is not bool or not isinstance(verdict.get('reason'),str):
                    raise ValueError('Invalid rule content validation')
                if verdict['contains_question']: raise ValueError('Rule content validation detected source question')
                vector=self.rule_embedder.rule(text)
                rule=create_rule(rule_id=f'{kind}_{index}',kind=kind,sample_index=index,condition=condition,
                                 instruction=instruction,vector=vector,source_role=candidate.role,
                                 candidate_call=sources[0],store=self.rule_store_mode,original_question=sample.question)
                rules.append(rule)
            except (KeyError,ValueError,TypeError,IndexError) as exc:
                errors.append({'kind':kind,'source_role':candidate.role,'error':type(exc).__name__+': '+str(exc)})
        return rules,summaries,errors,False

    def _sample(self, sample: MultimodalSample, index: int) -> dict[str, Any]:
        sample.validate_images()
        teacher,teacher_call=self._candidate('teacher',sample,sample.question,self.teacher_system,0,index,False)
        vote=[teacher]; vote_calls=[teacher_call]
        for number in range(1,5):
            candidate,call=self._candidate(f'student_{number}',sample,sample.question,self.student_system,number+1,index,True)
            vote.append(candidate);vote_calls.append(call)
        vote_selection=self._select(vote,sample.dataset)
        prefix,clause=split_question_clause(sample.question);rewrites=[]
        if self.rewrite_mode=='none':
            variants=[sample.question]*4; rewrite_calls=[]; student_images=[sample.image_paths[0]]*4
            nomem=vote; nomem_calls=list(vote_calls); nomem_selection=vote_selection
        elif self.rewrite_mode=='baseline':
            tutor_input=(clause+'\n\nPlease generate at least 6 different variations of the above question.' if sample.dataset in OPEN_DATASETS else clause)
            tutor=self._call(self.tutor_system,tutor_input,(),SamplingConfig(temperature=0.7,top_p=0.9,max_tokens=self.tutor_max_tokens,seed=self.seed+100*index+1))
            parser=parse_open_variants if sample.dataset in OPEN_DATASETS else parse_variants
            variants=[prefix+item for item in parser(tutor['response']['content'],clause)]
            rewrite_calls=[tutor]; student_images=[sample.image_paths[0]]*4
            nomem=[teacher];nomem_calls=[teacher_call,*rewrite_calls]
            for number,variant in enumerate(variants,1):
                candidate,call=self._candidate(f'student_{number}',sample,variant,self.student_system,number+1,index,True,[student_images[number-1]])
                nomem.append(candidate);nomem_calls.append(call)
            nomem_selection=self._select(nomem,sample.dataset)
        else:
            rw=Rewriter(self._call,self.output/'rewritten_images',self.seed)
            rewrites=[rw.rewrite(sample.question,sample.image_paths[0],self.rewrite_mode,index,n,sample.choices) for n in range(1,5)]
            variants=[item['question'] for item in rewrites]; student_images=[item['image_path'] for item in rewrites]
            rewrite_calls=[]
            for item in rewrites:
                for attempt in item['attempts']:
                    if attempt['tutor']: rewrite_calls.append(attempt['tutor'])
                    for key in ('text_validation','image_validation'):
                        if attempt[key] and attempt[key]['call']: rewrite_calls.append(attempt[key]['call'])
            nomem=[teacher];nomem_calls=[teacher_call,*rewrite_calls]
            for number,variant in enumerate(variants,1):
                candidate,call=self._candidate(f'student_{number}',sample,variant,self.student_system,number+1,index,True,[student_images[number-1]])
                nomem.append(candidate);nomem_calls.append(call)
            nomem_selection=self._select(nomem,sample.dataset)
        current_inputs=[(sample.image_paths[0],format_question(sample.question,sample.choices,sample.metadata))]+[(path,format_question(variant,sample.choices,sample.metadata)) for path,variant in zip(student_images,variants)]
        injection_gated=(self.inject_gate=='disagreement' and self._is_nomem_confident(nomem_selection,sample.dataset,nomem))
        accept_gated_fallback=False; rejected_full_meta=None
        adjudication_meta=None; adj_unanimous=False; adj_flaw=''
        pool10_meta=None
        if injection_gated:
            rule_text,history,records,verification_calls='',[],[],[]
            full=list(nomem); full_calls=list(nomem_calls); full_selection=nomem_selection
        elif self.fusion!='none':
            if self.fusion=='pool10_hard_rule':
                rule_text,history,records,verification_calls=self._rules_for_sample(sample,index,current_inputs)
                if sample.dataset in OPEN_DATASETS:
                    v2_image,v2_image_hash=self._enhanced_image_view(sample,index)
                    extra_sys=('\n'+VISUAL_GROUNDING_OPEN) + (('\n'+rule_text) if rule_text else '')
                else:
                    from .rule_memory import image_sha
                    v2_image,v2_image_hash=sample.image_paths[0],image_sha(sample.image_paths[0])
                    extra_sys=('\n'+rule_text) if rule_text else ''
            elif self.fusion=='pool10_visual_rule':
                rule_text,history,records,verification_calls=self._rules_for_sample(sample,index,current_inputs)
                v2_image,v2_image_hash=self._enhanced_image_view(sample,index)
                v2_hint=VISUAL_GROUNDING_OPEN if sample.dataset in OPEN_DATASETS else VISUAL_GROUNDING_CLOSED
                extra_sys=('\n'+v2_hint) + (('\n'+rule_text) if rule_text else '')
            elif self.fusion=='pool10_visual_only':
                rule_text,history,records,verification_calls='',[],[],[]
                v2_image,v2_image_hash=self._enhanced_image_view(sample,index)
                v2_hint=VISUAL_GROUNDING_OPEN if sample.dataset in OPEN_DATASETS else VISUAL_GROUNDING_CLOSED
                extra_sys='\n'+v2_hint
            else:
                from .rule_memory import image_sha
                rule_text,history,records,verification_calls='',[],[],[]
                v2_image,v2_image_hash=sample.image_paths[0],image_sha(sample.image_paths[0])
                extra_sys=''
            v2_teacher,v2_teacher_call=self._candidate(
                'v2_teacher',sample,sample.question,self.teacher_system+extra_sys,50,index,True,[v2_image]
            )
            v2_cands=[v2_teacher]; v2_calls=[v2_teacher_call]
            v2_students = 9 if self.fusion == 'pool15_sc' else 4
            for number in range(1, v2_students + 1):
                c2,call2=self._candidate(
                    f'v2_student_{number}',sample,sample.question,self.student_system+extra_sys,50+number,index,True,[v2_image]
                )
                v2_cands.append(c2); v2_calls.append(call2)
            full=[*nomem,*v2_cands]
            full_calls=[*nomem_calls,*verification_calls,*v2_calls]
            full_selection=self._select_pool10(full,sample.dataset)
            pool10_meta={
                'mode':self.fusion,
                'view2_image_hash':v2_image_hash,
                'enhanced_image_used':v2_image!=sample.image_paths[0],
                'rules_conditioned':bool(rule_text),
                'switched':full_selection.positive.answer!=nomem_selection.positive.answer,
                'nomem_answer':nomem_selection.positive.answer,
                'pool10_answer':full_selection.positive.answer,
                'pool10_support':len(full_selection.positive_roles),
            }
        elif self.adjudicate!='none':
            if self.adjudicate in ('contrastive_swap','rule_gated_swap'):
                rule_text,history,records,verification_calls=self._rules_for_sample(sample,index,current_inputs)
            else:
                rule_text,history,records,verification_calls='',[],[],[]
            should_adjudicate=(self.adjudicate!='rule_gated_swap') or bool(rule_text)
            challenger,chal_roles,inc_roles=(
                self._top2_challenger(nomem,nomem_selection,sample.dataset) if should_adjudicate else (None,(),())
            )
            if challenger is not None:
                from .tf_ttcl_direct_selection import DirectSelection
                switched,adj_unanimous,adj_flaw,adjudication_meta,adj_calls=self._adjudicate_pair(
                    sample,index,nomem_selection.positive,challenger,rule_text
                )
                if switched:
                    full_selection=DirectSelection(
                        positive=challenger,negative=nomem_selection.positive,
                        positive_roles=chal_roles,negative_roles=inc_roles,
                        reason='adjudicated_challenger_swap_consensus',
                        summarize_positive=True,summarize_negative=True,
                        similarity_ranking=nomem_selection.similarity_ranking,
                    )
                else:
                    full_selection=nomem_selection
                full=list(nomem); full_calls=[*nomem_calls,*verification_calls,*adj_calls]
            else:
                full=list(nomem); full_calls=[*nomem_calls,*verification_calls]; full_selection=nomem_selection
        else:
            rule_text,history,records,verification_calls=self._rules_for_sample(sample,index,current_inputs)
            if rule_text:
                full_teacher,full_teacher_call=self._candidate('teacher',sample,sample.question,self.teacher_system+'\n'+rule_text,0,index,False,[sample.image_paths[0],*history])
                full=[full_teacher];full_calls=[full_teacher_call,*rewrite_calls,*verification_calls]
                for number,variant in enumerate(variants,1):
                    system=self.student_system+'\n'+rule_text
                    candidate,call=self._candidate(f'student_{number}',sample,variant,system,number+1,index,True,[student_images[number-1],*history])
                    full.append(candidate);full_calls.append(call)
                full_selection=self._select(full,sample.dataset)
                if self.accept_gate=='monotonic' and not self._is_confidence_gain(full_selection,nomem_selection,sample.dataset):
                    accept_gated_fallback=True
                    rejected_full_meta={'support':self._positive_support(full_selection,sample.dataset),
                                        'ppl':full_selection.positive.ppl,'reason':full_selection.reason}
                    full=list(nomem); full_calls=[*nomem_calls,*verification_calls]; full_selection=nomem_selection
            elif self.rewrite_mode=='none':
                full=list(nomem); full_calls=[*nomem_calls,*verification_calls]; full_selection=nomem_selection
            else:
                full_teacher,full_teacher_call=teacher,teacher_call
                full=[full_teacher];full_calls=[full_teacher_call,*rewrite_calls,*verification_calls]
                for number,variant in enumerate(variants,1):
                    candidate,call=self._candidate(f'student_{number}',sample,variant,self.student_system,number+1,index,True,[student_images[number-1]])
                    full.append(candidate);full_calls.append(call)
                full_selection=self._select(full,sample.dataset)
        write_gated_easy=False
        write_gated_uncertain=False
        if self.adjudicate=='contrastive_swap_nomem' or self.fusion in ('pool10_sc','pool10_visual_only','pool15_sc'):
            written,summary_calls,errors,write_gated=[],[],[],False
        elif self.write_scope=='hard_only' and self._is_nomem_confident(nomem_selection,sample.dataset,nomem):
            written,summary_calls,errors,write_gated=[],[],[],False
            write_gated_easy=True
        elif self.write_scope=='unanimous_only' and not self._is_nomem_confident(nomem_selection,sample.dataset,nomem):
            written,summary_calls,errors,write_gated=[],[],[],False
            write_gated_uncertain=True
        else:
            written,summary_calls,errors,write_gated=self._new_rules(
                sample,index,full_selection,full_calls,
                adjudication_unanimous=adj_unanimous,adjudication_flaw=adj_flaw,
            )
            full_calls.extend(summary_calls)
        greedy_answer='' if teacher.answer.startswith('__unparsed_') else teacher.answer
        rule_meta={'store':self.rule_store_mode,'query_mode':self.query_mode,
                   'phase':self.phase,'records':records,'injected_evidence_hashes':[r['image_hash'] for r in records if r['injected'] and 'image_hash' in r],
                   'errors':errors}
        if self.inject_gate!='always':
            rule_meta['injection_gated_confident']=injection_gated
        if self.accept_gate!='always':
            rule_meta['accept_gated_fallback']=accept_gated_fallback
            if rejected_full_meta is not None:
                rule_meta['rejected_full_meta']=rejected_full_meta
        if self.adjudicate!='none':
            rule_meta['adjudication']=adjudication_meta
        if self.fusion!='none':
            rule_meta['pool10']=pool10_meta
        if self.write_scope!='all':
            rule_meta['write_gated_easy']=write_gated_easy
            rule_meta['write_gated_uncertain']=write_gated_uncertain
        if self.min_positive_support>1:
            rule_meta['write_gated_low_consensus']=write_gated
            rule_meta['positive_support']=self._positive_support(full_selection,sample.dataset)
        return {'sample_index':index,'sample_id':sample.sample_id,'dataset':sample.dataset,
                'image_hashes':teacher_call['image_hashes'],'original_question':sample.question,'choices':list(sample.choices),
                'variants':variants,'rewrites':rewrites,'retrieved_rules':{'positive':[],'negative':[]},
                'memory_size_before':len(self.rules),'rule_memory':rule_meta,
                'arms':{'greedy':{'answer':greedy_answer,'final_answer':(teacher.response.content if sample.dataset in OPEN_DATASETS else boxed_final_answer(teacher.response.content) if raw_final_answer(teacher.response.content) else ''),'calls':[teacher_call],'usage':self._usage([teacher_call])},
                        'vote_no_rewrite':{**self._selection_record(vote_selection,open_task=sample.dataset in OPEN_DATASETS),'calls':vote_calls,'usage':self._usage(vote_calls)},
                        'select_no_memory':{**self._selection_record(nomem_selection,open_task=sample.dataset in OPEN_DATASETS),'calls':nomem_calls,'usage':self._usage(nomem_calls)},
                        'tf_ttcl_mm_direct':{**self._selection_record(full_selection,open_task=sample.dataset in OPEN_DATASETS),'calls':full_calls,'usage':self._usage(full_calls)}},
                'written_rules':[r.to_dict() for r in written],'labels_read':False}

    def run(self) -> None:
        self.output.mkdir(parents=True,exist_ok=True)
        start=self._resume_rules();self._write_manifest('running',start)
        for index in range(start,len(self.samples)):
            self.current_index=index
            try: row=self._sample(self.samples[index],index)
            except Exception as error:
                self._write_manifest('failed: '+type(error).__name__+': '+str(error),index);raise
            with self.predictions.open('a',encoding='utf-8') as f:
                f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
            new=[RuleEntry.from_dict(value) for value in row['written_rules']]
            self.store.commit(index,self.predictions,new);self.rules.extend(new)
            self._write_manifest('running',index+1)
            print(json.dumps({'index':index,'sample_id':row['sample_id'],'rules_before':row['memory_size_before'],
                              'injected':sum(x['injected'] for x in row['rule_memory']['records']),
                              'new_rules':len(new),'rule_errors':len(row['rule_memory']['errors'])}),flush=True)
        self._write_manifest('completed',len(self.samples))
