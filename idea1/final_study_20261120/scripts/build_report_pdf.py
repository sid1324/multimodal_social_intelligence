"""Rebuild the evidence draft; final evidence and visual review remain required."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'.report-tools'))
import pypandoc

output = ROOT/'output/pdf/study_evidence_draft.pdf'
output.parent.mkdir(parents=True, exist_ok=True)
pypandoc.convert_file(str(ROOT/'REPORT_EVIDENCE_DRAFT.md'), to='pdf',
    format='markdown+tex_math_single_backslash', outputfile=str(output),
    extra_args=['--pdf-engine=/Users/siddharthsingh/.local/bin/tectonic',
                '--resource-path='+str(ROOT), '-V', 'geometry:margin=0.85in',
                '-V', 'fontsize=10pt'])
print(output)
