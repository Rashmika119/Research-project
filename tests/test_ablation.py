"""Offline controlled-experiment contracts and derivatives; no optimizer steps."""
import ast
import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import nbformat
import torch
import yaml
from tests.helpers import fake_lm,make_tokens
from training.ablation_study import make_config,load_protocol,budget,VARIANTS,verify_manifest
from training.variants import build_scratch_model,independent_text
from training.research_pipeline import model_diagnostics,trainable_state,load_model_state,state_fingerprint

ROOT=Path(__file__).resolve().parents[1]

class AblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_e7_contract(self):
        p=load_protocol()
        self.assertEqual((p['experiment'],p['branch']), (7,'experiment/e7-gated-l2'))
        cfg=make_config()
        self.assertEqual((cfg.variant,cfg.warmup,cfg.l2_coefficient), (VARIANTS[5],10,.01))
        self.assertEqual(budget(cfg)['optimizer_steps'],5700)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'invalid.yaml'
            p['config']['l2_coefficient']=0
            path.write_text(yaml.safe_dump(p))
            with self.assertRaises(ValueError):make_config(path)

    def test_six_configuration_contracts(self):
        template=load_protocol()
        for i,variant in enumerate(VARIANTS):
            p=copy.deepcopy(template)
            p['experiment']=i
            p['config'].update(variant=variant,l2_coefficient=0,warmup=10 if i>=4 else 0,
                lm_name='' if i==0 else 'roberta-base',text_dir='' if i==0 else 'data/text/fb15k237')
            with tempfile.TemporaryDirectory() as directory:
                path=Path(directory)/'config.yaml';path.write_text(yaml.safe_dump(p))
                cfg=make_config(path)
                b=budget(cfg)
                self.assertEqual((b['steps_per_epoch'],b['optimizer_steps'],b['last_batch_size']),(57,5700,1579))
                self.assertEqual(b['warmup_updates'],570 if i>=4 else 0)
                self.assertEqual(b['encoder_executions'],5700 if i==0 else 10830 if i>=4 else 11400)
                self.assertEqual(independent_text(variant),i>=2)
                p['config']['dataset']='fb15k';path.write_text(yaml.safe_dump(p))
                with self.assertRaises(ValueError):make_config(path)

    @patch('models.frozen_lm.load_pretrained_model',side_effect=fake_lm)
    def test_equations_sharing_and_prompt_gradients(self,_):
        edges=torch.tensor([[0,1,2,3,1,2,3,0],[1,2,3,0,0,1,2,3]])
        types=torch.tensor([0,1,0,1,2,3,2,3])
        tokens=(make_tokens(4),make_tokens(2))
        structural_hashes=[]
        for i,variant in enumerate(VARIANTS):
            torch.manual_seed(0)
            model=build_scratch_model(variant,4,2,make_config().model).eval()
            structural=getattr(model,'structural',model)
            structural_hashes.append(state_fingerprint(structural))
            self.assertEqual(model_diagnostics(model)['unique_rgat_layers'],2)
            if i==0:continue
            self.assertEqual(model_diagnostics(model)['integrated_layer_executions'],4)
            self.assertFalse(any(p.requires_grad for p in model.bridge.lm.parameters()))
            pooled=(None,None) if i==1 else tuple(model.bridge.lm.encode_text(**t) for t in tokens)
            e,r=model(edges,types,torch.arange(4),torch.arange(2),*tokens,edges,
                      text_batch_size=2,entity_pooled=pooled[0],relation_pooled=pooled[1])
            h=structural.encode(edges,types)
            r0=structural.scorer.relation_emb.weight
            te=model.project_text(h,tokens[0],pooled[0],2)
            tr=model.project_text(r0,tokens[1],pooled[1],2)
            gated=i==5
            u=h+(model.entity_text_gate.tanh() if gated else 1)*te
            v=structural.refine(u,edges,types)
            wanted=v if i in (1,2) else u+(model.refinement_gate.tanh() if gated else 1)*v
            torch.testing.assert_close(e,wanted)
            torch.testing.assert_close(r,r0+(model.relation_text_gate.tanh() if gated else 1)*tr)
            self.assertEqual(len([n for n,p in model.named_parameters() if n.endswith('_gate')]),3 if gated else 0)
            (e.square().sum()+r.square().sum()).backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in model.bridge.lm_to_kg.parameters()))
            self.assertTrue(all(p.grad is None for p in model.bridge.lm.parameters()))
            if i==1:
                self.assertGreater(model.bridge.kg_to_lm.weight.grad.abs().sum(),0)
                self.assertTrue(any(c['inputs_embeds'] for c in model.bridge.lm.lm.calls))
                with self.assertRaises(ValueError):model.project_text(h,tokens[0],torch.zeros(4,8),2)
            # Serialization includes prompts/projection/gates, never the frozen LM weights.
            saved=copy.deepcopy(trainable_state(model))
            self.assertFalse(any(k.startswith('bridge.lm.lm.') for k in saved))
            load_model_state(model,saved)
            for k,v in saved.items():torch.testing.assert_close(trainable_state(model)[k],v,rtol=0,atol=0)
            model.zero_grad(set_to_none=True)
            structural.encode(edges,types).square().sum().backward()
            self.assertTrue(all(p.grad is None for p in model.bridge.parameters()))
        self.assertEqual(len(set(structural_hashes)),1)

    def test_notebook_branch_and_yaml_wiring(self):
        from notebooks.build_experiment_notebook import notebook
        nb=json.loads((ROOT/'notebooks/experiment.ipynb').read_text())
        self.assertEqual(nb,notebook());nbformat.validate(nbformat.from_dict(nb))
        text='\n'.join(c['source'] for c in nb['cells'])
        self.assertIn("REPO_REF = "+repr(load_protocol()['branch']),text)
        self.assertIn("'--config',str(CONFIG_PATH)",text)
        self.assertIn('experiment_config.yaml',text)
        for cell in nb['cells']:
            if cell['cell_type']=='code':ast.parse(cell['source'])

    def test_cli_passes_active_yaml_to_existing_training_runner(self):
        import sys
        from training.ablation_study import main,COUNTS
        m={'dataset':'fb15k237','max_entities':0,'subset_seed':0,'selection_strategy':'full_original_splits',
           'statistics':dict(zip(('entities','relations','train_triples','valid_triples','test_triples'),COUNTS))}
        with tempfile.TemporaryDirectory() as directory, patch.object(sys,'argv',['run_experiment.py','--output-dir',directory,'--resume']), patch('torch.cuda.is_available',return_value=True), patch('training.ablation_study.prepare_data',return_value=(None,None,None,m)) as prepare, patch('training.ablation_study.run_experiment',return_value={}) as run, patch('training.ablation_reports.report'):
            main()
            self.assertEqual(asdict(run.call_args.args[0]),asdict(make_config()))
            self.assertTrue(run.call_args.kwargs['resume'])
            self.assertEqual(prepare.call_args.kwargs['dataset'],'fb15k237')
            snapshot=json.loads((Path(directory)/'experiment_config.json').read_text())
            self.assertEqual(snapshot,load_protocol())

    def test_reports_use_saved_epoch_and_step_budgets(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot  # Initialize decorators before mocking Figure.savefig.
        from training.ablation_reports import report
        from training.ablation_study import COUNTS
        cfg=make_config()
        b=budget(cfg)
        metrics={'MRR':.2,'Hits@1':.1,'Hits@3':.2,'Hits@10':.4,'Optimistic_MRR':.2,
                 'Tie_query_fraction':0.,'Mean_tied_candidates':1.,'Max_tied_candidates':1}
        history=[]
        for epoch in range(1,cfg.epochs+1):
            row={'epoch':epoch,'phase':'structural_warmup' if epoch<=cfg.warmup else 'main',
                 'optimizer_steps':epoch*b['steps_per_epoch'],'loss':.5,
                 'step_losses':[{'positive_count':4831 if k<56 else 1579,'optimizer_step':(epoch-1)*57+k+1,'loss':.5} for k in range(57)]}
            if epoch%5==0:row['validation']=dict(metrics)
            history.append(row)
        first=next(h['epoch'] for h in history if h['epoch']>cfg.warmup and 'validation' in h)
        self.assertEqual(first, 15)
        history[9]['validation']['MRR'] = .99  # Warmup cannot win even with a higher score.
        result={'settings':asdict(cfg),'status':'complete','candidate_entities':COUNTS[0],
                'ranking_policy':'average_exact_ties','final_epoch':100,'optimizer_steps':5700,
                'history':history,'best_epoch':first,'validation':metrics,'test':None,
                'duration_seconds':1.,'architecture_diagnostics':{},'dataset_sha256':'fixture',
                'manifest_sha256':'fixture','environment':{},'numerical_policy':{},
                'subset_statistics':dict(zip(('entities','relations','train_triples','valid_triples','test_triples'),COUNTS))}
        with tempfile.TemporaryDirectory() as directory, patch('matplotlib.figure.Figure.savefig'):
            self.assertEqual((cfg.lr,cfg.l2_coefficient,cfg.eval_every,cfg.validation_only),(.01,.01,5,True))
            summary=report(directory,result)
            self.assertNotIn('test,',(Path(directory)/'metrics.csv').read_text())
            self.assertEqual(summary['budget']['optimizer_steps'],5700)
            self.assertEqual(len((Path(directory)/'steps.csv').read_text().splitlines()),5701)
            result['optimizer_steps']=5699
            with self.assertRaises(ValueError):report(directory,result)

    def test_manifest_rejects_wrong_dataset(self):
        from training.ablation_study import COUNTS
        m={'dataset':'fb15k237','max_entities':0,'subset_seed':0,'selection_strategy':'full_original_splits',
           'statistics':dict(zip(('entities','relations','train_triples','valid_triples','test_triples'),COUNTS))}
        verify_manifest(m)
        m['dataset']='fb15k'
        with self.assertRaises(ValueError):verify_manifest(m)
