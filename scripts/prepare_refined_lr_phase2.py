"""Copy completed phase 1 into independent phase-2 experiment directories."""
import shutil
import tempfile
from pathlib import Path

from psyche_nn.artifacts import digest, read_json, sha256, write_json
from psyche_nn.config import ROOT, load_config
from psyche_nn.pipeline import _collect_phase1, select_top_phase1
from psyche_nn.retention import validation_winners


def main():
    source = ROOT / 'outputs/grid_35_refined_lr'
    original = read_json(source / 'config.resolved.json')
    if read_json(source / 'phase_1_status.json')['status'] != 'complete':
        raise ValueError('Source phase 1 is not complete')
    source_manifest = read_json(source / 'manifest.json')
    for name in ('refined_lr_0', 'refined_lr_001'):
        config = load_config(ROOT / f'configs/{name}.json')
        for key in ('n_features', 'seed', 'grid', 'smoke_test'):
            if config.get(key) != original.get(key):
                raise ValueError(f'Phase-1 setting differs: {key}')
        for key in ('training', 'architectures'):
            if config[key]['phase_1'] != original[key]['phase_1']:
                raise ValueError(f'Phase-1 setting differs: {key}')
        if sha256(config['data_path']) != source_manifest['dataset_sha256']:
            raise ValueError('Dataset differs from the original experiment')
        results = _collect_phase1(config, source)
        sources = select_top_phase1(results, config['top_k'])
        keepers = {r['stage'] for r in validation_winners(results) + sources}
        for stage in keepers:
            for filename in ('best.pt', 'history.json'):
                if not (source / stage / filename).is_file():
                    raise ValueError(f'Missing retained artifact: {stage}/{filename}')
        marker = {'source': 'outputs/grid_35_refined_lr',
                  'phase_1_manifest_fingerprint': source_manifest['fingerprint'],
                  'phase_1_results_sha256': sha256(source / 'phase_1_results.json'),
                  'target_config_digest': digest(config), 'copied_phase_1_models': len(results)}
        target = Path(config['output_dir'])
        if target.exists():
            if not (target/'phase_1_import.json').exists() or read_json(target/'phase_1_import.json') != marker:
                raise ValueError(f'Refusing to overwrite an existing experiment: {target}')
            _collect_phase1(config, target)
            print(f'Already prepared: {target}')
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f'.{name}_', dir=target.parent))
        try:
            for result in results:
                shutil.copytree(source/result['stage'], temporary/result['stage'])
            for filename in ('splits.json', 'phase_1_status.json', 'phase_1_results.json'):
                shutil.copy2(source/filename, temporary/filename)
            # Never copy the run manifest: phase 2 has different settings and gets a new signature.
            write_json(temporary/'phase_1_import.json', marker)
            _collect_phase1(config, temporary)
            temporary.rename(target)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        print(f'Prepared: {target}; phase-1 models={len(results)}, sources={len(sources)}')


if __name__ == '__main__':
    main()
