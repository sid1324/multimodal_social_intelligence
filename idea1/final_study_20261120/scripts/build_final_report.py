"""Render the evidence source with the local ICML style; not a final submission."""
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.report-tools'))
import pypandoc

build = ROOT / 'tmp/pdfs/icml_final_build'
build.mkdir(parents=True, exist_ok=True)
style = ROOT.parent / 'review_work/icml2026'
for name in ('icml2026.sty', 'icml2026.bst', 'fancyhdr.sty'):
    shutil.copy2(style / name, build / name)
shutil.copy2(ROOT / 'research/references.bib', build / 'references.bib')
CITATIONS = {
    'NormBank': 'ziems2023normbank', 'NormLens': 'han2023normlens',
    'EgoNormia': 'rezaei2025egonormia', 'Saha et al.': 'saha2024curriculum',
    'LoRA': 'hu2021lora', 'DropAttention': 'lin2019dropattention',
    'DropKey': 'li2023dropkey', 'Dropout Decoding': 'fang2025dropout',
    'HWP': 'wang2026hwp', 'CoCoT': 'park2026cocot',
    'VideoNorms': 'varimalla2026videonorms', 'UnIVAL, TMLR 2023': 'shukor2023unival',
}


def latex(text):
    return pypandoc.convert_text(text, to='latex', format='markdown+tex_math_single_backslash',
                                extra_args=['--shift-heading-level-by=-1']).strip()


lines = (ROOT / 'FINAL_REPORT.md').read_text().splitlines()[1:]
converted = []
heading = 'Evidence summary'
i = 0
while i < len(lines):
    line = lines[i]
    line = re.sub(r'\[([^]]+)\]\((https?[^)]+)\)',
                  lambda m: m[0] + (r' \citep{' + CITATIONS[m[1]] + '}'
                                     if m[1] in CITATIONS else ''), line)
    if line.startswith('##'):
        heading = line.lstrip('# ').strip()
    if line.startswith('|'):
        table = []
        while i < len(lines) and lines[i].startswith('|'):
            cells = [v.strip() for v in lines[i].strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?', c) for c in cells):
                table.append(cells)
            i += 1
        columns = len(table[0])
        assert all(len(row) == columns for row in table)
        converted.append(r'\begin{table*}[t]\centering\small' + '\n' +
                         r'\caption{' + latex(heading) + '}\n' +
                         r'\begin{tabularx}{\textwidth}{' + r'>{\raggedright\arraybackslash}X' * columns + '}\n' +
                         r'\toprule' + '\n' +
                         '\n'.join(' & '.join(latex(c) for c in row) + r' \\' +
                                   ('\n' + r'\midrule' if n == 0 else '') for n, row in enumerate(table)) +
                         '\n' + r'\bottomrule\end{tabularx}\end{table*}' + '\n')
        continue
    image = re.fullmatch(r'!\[(.*?)\]\((.*?)\)', line)
    if image:
        converted.append(r'\begin{figure*}[t]\centering' + '\n' +
                         r'\includegraphics[width=.88\textwidth]{' + str(ROOT / image[2]) + '}' + '\n' +
                         r'\caption{' + latex(image[1]) + r'}\end{figure*}')
    elif line == r'\newpage':
        converted.append(r'\clearpage\bibliographystyle{icml2026}\bibliography{references}'
                         + '\n' + r'\clearpage\onecolumn')
    else:
        converted.append(line)
    i += 1
body = latex('\n'.join(converted))
body = body.replace(
    r'\ell_d(x,q;\phi)=-\sum_c q_c\log p_\phi(a_{d,c}\mid x),' + '\n' +
    r'\qquad L_t=\frac{1}{16}\sum_{(x,q)\in B_t}\ell_{d_t}(x,q;\phi).',
    r'\begin{aligned}' + '\n' +
    r'\ell_d(x,q;\phi)&=-\sum_c q_c\log p_\phi(a_{d,c}\mid x),\\' + '\n' +
    r'L_t&=\frac{1}{16}\sum_{(x,q)\in B_t}\ell_{d_t}(x,q;\phi).\end{aligned}')
body = body.replace(
    r'\widehat\Delta=\frac{1}{400}\sum_{i=1}^{400}' + '\n' +
    r'\left[\frac{1}{3}\sum_{s\in\{17,29,43\}}' + '\n' +
    r'(Y_{\mathrm{curriculum},s,i}-Y_{\mathrm{mixture},s,i})\right].',
    r'\begin{aligned}' + '\n' +
    r'\widehat\Delta&=\frac{1}{400}\sum_{i=1}^{400}d_i,\\' + '\n' +
    r'd_i&=\frac{1}{3}\sum_{s\in\{17,29,43\}}(Y_{C,s,i}-Y_{M,s,i}).\end{aligned}')
body = body.replace('primary estimate is',
                    'primary estimate is (with C denoting curriculum and M denoting mixture)')
# File paths are evidence pointers and must wrap within a column.
body = re.sub(r'\\texttt\{([^{}]*[/_][^{}]*)\}',
              lambda m: r'\path{' + m[1].replace(r'\_', '_') + '}', body)
preamble = r'''\documentclass{article}
\usepackage{microtype,graphicx,booktabs,tabularx,array,amsmath,amssymb}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\usepackage{xurl}
\usepackage{hyperref}
\usepackage[preprint]{icml2026}
\makeatletter
\renewcommand{\Notice@String}{Final course study report. Publication decision: NO-GO.}
\gdef\icmlcorrespondingauthor@text{not designated; see authorship disclosure}
\makeatother
\hypersetup{pdfsubject={Final course report; not a conference submission}}
\providecommand{\tightlist}{\setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\providecommand{\pandocbounded}[1]{#1}
\icmltitlerunning{\fontsize{8}{9}\selectfont Social-norm study: final report}
\begin{document}
\twocolumn[
\icmltitle{Multimodal Social-Norm Learning:\\Final Course Study and Publication Decision}
\begin{icmlauthorlist}
\icmlauthor{Multimodal Machine Learning Course Project}{course}
\end{icmlauthorlist}
\icmlaffiliation{course}{Prepared for Siddharth Singh. Authorship and contributions are disclosed at the end.}
\vskip 0.3in
]
\printAffiliationsAndNotice{}
'''
tex = build / 'study_final_report.tex'
tex.write_text(preamble + body + '\n' + r'\end{document}' + '\n')
out = ROOT / 'output/pdf'
out.mkdir(parents=True, exist_ok=True)
subprocess.run(['/Users/siddharthsingh/.local/bin/tectonic', '--keep-logs',
                '--outdir', str(out), str(tex)], cwd=build, check=True)
print(out / 'study_final_report.pdf')
