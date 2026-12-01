"""Configuración común de los tests.

Añade `src/` al path para poder importar `f5_tts` aunque el paquete no esté
instalado en el entorno que ejecuta pytest.
"""

import sys
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1] / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
