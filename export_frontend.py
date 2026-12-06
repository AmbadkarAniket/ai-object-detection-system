"""Generate a standalone static site for Vercel, without Node or a JS framework."""
import hashlib
import shutil
from pathlib import Path
from jinja2 import Environment, FileSystemLoader, select_autoescape

ROOT = Path(__file__).resolve().parent


def main():
    output = ROOT / 'frontend'
    output.mkdir(exist_ok=True)
    files = [ROOT / 'templates/index.html', ROOT / 'static/script.js', ROOT / 'static/style.css']
    version = hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()[:12]
    environment = Environment(loader=FileSystemLoader(ROOT / 'templates'), autoescape=select_autoescape(['html']))
    html = environment.get_template('index.html').render(
        hosted=True, asset_version=version,
        url_for=lambda endpoint, filename, **kwargs: f'./{filename}?v={version}')
    (output / 'index.html').write_text(html, encoding='utf-8')
    for name in ('style.css', 'script.js'):
        shutil.copy2(ROOT / 'static' / name, output / name)
    config = output / 'config.js'
    if not config.exists():
        config.write_text("// Set your Render HTTPS service URL here; this is a public URL, not a secret.\nwindow.OBJECT_DETECTOR_CONFIG = { apiBaseUrl: '', hosted: true };\n", encoding='utf-8')
    print(f'Static frontend ready: {output}')
    print('Set the Render URL in frontend/config.js before publishing.')


if __name__ == '__main__':
    main()
