"""One-command numerical reproduction, plotting, and XeLaTeX compilation."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-figures', action='store_true', help='Keep the included vector PDFs.')
    parser.add_argument('--skip-latex', action='store_true', help='Run only numerical and graphical reproduction.')
    args = parser.parse_args()
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['MPLCONFIGDIR'] = str(ROOT / 'build' / 'matplotlib')
    (ROOT / 'build').mkdir(exist_ok=True)
    for script in ['generate_data.py', 'verify.py'] + ([] if args.skip_figures else ['plot_figures.py']):
        subprocess.run([sys.executable, '-B', str(ROOT / 'code' / script)], cwd=ROOT, env=env, check=True)
    if not args.skip_latex:
        engine = shutil.which('xelatex')
        if engine is None:
            raise RuntimeError('XeLaTeX was not found. Install a TeX distribution or use --skip-latex.')
        build = PAPER / 'build'
        build.mkdir(exist_ok=True)
        bibtex = shutil.which('bibtex')
        if bibtex is None:
            raise RuntimeError('BibTeX was not found; install a TeX distribution.')
        commands = [[engine, '-interaction=nonstopmode', '-halt-on-error',
                     f'-output-directory={build}', 'main.tex'],
                    [bibtex, str(build / 'main')]]
        commands.extend([[engine, '-interaction=nonstopmode', '-halt-on-error',
                          f'-output-directory={build}', 'main.tex']] * 3)
        commands.append([engine, '-interaction=nonstopmode', '-halt-on-error',
                         f'-output-directory={build}', 'title_page.tex'])
        commands.append([engine, '-interaction=nonstopmode', '-halt-on-error',
                         f'-output-directory={build}', 'cover_letter.tex'])
        for run, command in enumerate(commands, 1):
            with (build / f'compile-{run}.txt').open('w', encoding='utf-8') as stream:
                subprocess.run(command, cwd=PAPER, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
        log = (build / 'main.log').read_text(encoding='utf-8', errors='replace')
        if any(s in log for s in ['undefined references', 'undefined citations', 'LaTeX Error:']):
            raise RuntimeError('Inspect build/main.log for unresolved LaTeX errors.')
        shutil.copy2(build / 'cover_letter.pdf', PAPER / 'NAJEF_cover_letter.pdf')
        print('Compiled manuscript: ' + str(build / 'main.pdf'))
    print('Reproduction completed successfully.')


if __name__ == '__main__':
    main()
