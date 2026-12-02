"""Extract the CUDA program from every raw answer by one fixed rule (Section 3.4):
the LAST fenced code block that contains 'main(', copied byte for byte.
Answers without such a block are counted as having no program.

    python src/extract_cuda.py            -> cuda_programs/<stage>/<Model>_R<run>.cu
"""
import json, os, re, glob, csv
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGES = {'cuda': 'trial1', 'cuda_ref1': 'round1', 'cuda_ref2': 'round2'}
FENCE = re.compile(r'```[^\n]*\n(.*?)```', re.S)

def extract(text):
    blocks = [b for b in FENCE.findall(text) if 'main(' in b]
    return blocks[-1] if blocks else None

if __name__ == '__main__':
    log = []
    for src, stage in STAGES.items():
        out = os.path.join(ROOT, 'cuda_programs', stage); os.makedirs(out, exist_ok=True)
        for p in sorted(glob.glob(os.path.join(ROOT, 'llm_outputs', src, '*', 'run_*.json'))):
            model = os.path.basename(os.path.dirname(p)); run = re.search(r'run_(\d+)', p).group(1)
            code = extract(json.load(open(p, encoding='utf-8'))['choices'][0]['message']['content'])
            name = f'{model}_R{run}.cu'
            if code is not None:
                open(os.path.join(out, name), 'w', encoding='utf-8').write(code)
            log.append((stage, model, run, code is not None))
    with open(os.path.join(ROOT, 'cuda_programs', 'extraction_log.csv'), 'w', newline='') as f:
        csv.writer(f).writerows([('stage', 'model', 'run', 'program_found')] + log)
    print(sum(1 for r in log if r[3]), 'programs extracted from', len(log), 'answers')
