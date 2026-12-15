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
# os testes que plotam não podem gravar o cache de feições (apps/nwc_mapa.py)
# no HOME do usuário: aponta para um diretório temporário da sessão

import pytest

@pytest.fixture(autouse=True, scope="session")
def _cache_mapa_temporario(tmp_path_factory):
    lmp = pytest.MonkeyPatch()
    lmp.setenv("CLS_MAPA_CACHE", str(tmp_path_factory.mktemp("nwc_mapa")))
    yield
    lmp.undo()

# < ambiente cls >---------------------------------------------------------------------

# a suíte não depende do cls.env de quem a roda (~/.config/cls/cls.env): os
# scripts shell testados herdam este ambiente e não carregam nada de lá
os.environ["CLS_ENV_FILE"] = os.devnull

# o repo cls.common irmão: na instalação (~/Public/cls.<proj> ao lado de
# ~/Public/cls.common) ou no checkout de desenvolvimento (<raiz>/cls.common, com o
# projeto em <raiz>/<nn>.<proj>/cls.<proj>); o primeiro que existir
CLST_CLS_COMMON = [pathlib.Path(__file__).resolve().parents[li_nivel] / "cls.common"
                   for li_nivel in (2, 3)]
CPTH_CLS_COMMON = next((lpth for lpth in CLST_CLS_COMMON if lpth.is_dir()), CLST_CLS_COMMON[-1])

# cls_common.sh: CLS_LIB do ambiente ou o cls.common irmão
os.environ.setdefault("CLS_LIB", str(CPTH_CLS_COMMON / "bash"))

# pacote Python comum (cls_common): CLS_PYLIB do ambiente ou o cls.common
# irmão -- no sys.path desta suíte e no PYTHONPATH dos subprocessos (os
# scripts shell o recebem de novo por cls_setup_pythonpath, sem repetir)
os.environ.setdefault("CLS_PYLIB", str(CPTH_CLS_COMMON / "python"))
if os.environ["CLS_PYLIB"] not in sys.path:
    sys.path.insert(0, os.environ["CLS_PYLIB"])
if os.environ["CLS_PYLIB"] not in os.environ.get("PYTHONPATH", "").split(":"):
    os.environ["PYTHONPATH"] = ":".join(filter(None, (os.environ["CLS_PYLIB"],
                                                      os.environ.get("PYTHONPATH"))))

# < the end >--------------------------------------------------------------------------
