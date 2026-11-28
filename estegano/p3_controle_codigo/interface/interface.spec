# -*- mode: python ; coding: utf-8 -*-
# Executável da interface do P3. Gere de dentro desta pasta:
#     pyinstaller --noconfirm interface.spec
# O executável fica em dist/esteganografia_p3.exe (precisa do Ollama rodando na máquina).
from PyInstaller.utils.hooks import collect_data_files


a = Analysis(
    ['interface.py'],
    pathex=['../../..'],  # raiz do repositório, onde está o pacote estegano
    binaries=[],
    datas=collect_data_files('customtkinter'),  # temas e fontes do customtkinter, de onde ele estiver instalado
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='esteganografia_p3',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
