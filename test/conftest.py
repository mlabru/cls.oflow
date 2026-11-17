# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

conftest
configuração compartilhada pela suíte de testes unitários (backend do
matplotlib, cache do mapa em diretório temporário)

2026.ago  mlabru  initial version (Linux/Python)
"""
# < matplotlib backend >-----------------------------------------------------------------
# força um backend não-interativo antes que qualquer módulo sob teste importe
# matplotlib.pyplot, evitando falha em ambiente sem display (headless/CI)

import os
import pathlib
import sys
import matplotlib
matplotlib.use("Agg")

# < cache do mapa >-----------------------------------------------------------------------
# os testes que plotam não podem gravar o cache de feições (apps/ofl_mapa.py)
# no HOME do usuário: aponta para um diretório temporário da sessão

import pytest

@pytest.fixture(autouse=True, scope="session")
def _cache_mapa_temporario(tmp_path_factory):
    lmp = pytest.MonkeyPatch()
    lmp.setenv("OFL_MAPA_CACHE", str(tmp_path_factory.mktemp("ofl_mapa")))
    yield
    lmp.undo()

# < ambiente cls >---------------------------------------------------------------------

# a suíte não depende do cls.env de quem a roda (~/.config/cls/cls.env): os
# scripts shell testados herdam este ambiente e não carregam nada de lá
os.environ["CLS_ENV_FILE"] = os.devnull

# cls_common.sh: CLS_LIB do ambiente ou, no checkout de desenvolvimento, o
# repo cls.common irmão (<raiz>/cls.common, com o projeto em
# <raiz>/<nn>.<proj>/cls.<proj>)
os.environ.setdefault("CLS_LIB", str(pathlib.Path(__file__).resolve().parents[3]
                                     / "cls.common" / "bash"))

# pacote Python comum (cls_common): CLS_PYLIB do ambiente ou o cls.common
# irmão -- no sys.path desta suíte e no PYTHONPATH dos subprocessos (os
# scripts shell o recebem de novo por cls_setup_pythonpath, sem repetir)
os.environ.setdefault("CLS_PYLIB", str(pathlib.Path(__file__).resolve().parents[3]
                                       / "cls.common" / "python"))
if os.environ["CLS_PYLIB"] not in sys.path:
    sys.path.insert(0, os.environ["CLS_PYLIB"])
if os.environ["CLS_PYLIB"] not in os.environ.get("PYTHONPATH", "").split(":"):
    os.environ["PYTHONPATH"] = ":".join(filter(None, (os.environ["CLS_PYLIB"],
                                                      os.environ.get("PYTHONPATH"))))

# < the end >--------------------------------------------------------------------------
