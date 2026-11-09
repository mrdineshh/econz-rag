import json

with open('data/template_inspection_report.json', 'r', encoding='utf-8') as f:
    d = json.load(f)

for t in d.get('pptx_templates', []):
    if 'Standard' not in t['gcs_path']:
        continue
    print('Template:', t['gcs_path'])
    for s in t['slides']:
        print(f"\n==================================================")
        print(f"Slide {s['slide_index']}: {s['title_preview']}")
        print(f"==================================================")
        for sh in s['shapes']:
            if sh['has_text'] and sh['text_preview']:
                print(f"  Shape [{sh['shape_name']}]:\n    {repr(sh['text_preview'])}")
