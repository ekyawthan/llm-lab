"""Package the static book companion without Git metadata or source PDF text."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
root = Path(__file__).resolve().parents[1]
paths = [root / n for n in ('index.html', '.nojekyll', 'README.md', 'BOOK-SOURCES.md', 'VERIFICATION.md')]
for folder, pattern in [('assets','*'), ('chapters','*/index.html'), ('tests','*.cjs'), ('scripts','*.py')]:
    paths.extend((root / folder).glob(pattern))
output = root / 'llm-lab-github-pages.zip'
with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
    for path in sorted(paths):
        if path.is_file() and path.name != '.DS_Store':
            archive.write(path, path.relative_to(root).as_posix())
with ZipFile(output) as archive:
    assert archive.testzip() is None
    assert len([name for name in archive.namelist() if name.startswith('chapters/') and name.endswith('index.html')]) == 7
    assert '.nojekyll' in archive.namelist() and 'BOOK-SOURCES.md' in archive.namelist()
    assert not any(name.endswith('.pdf') or 'source.txt' in name for name in archive.namelist())
    print(f'Verified {len(archive.namelist())} files in {output.name} ({output.stat().st_size:,} bytes)')
