# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

ofl_persistencia

"previsão" de referência do painel de persistência do mosaico: o último
volume observado, parado, repetido em todos os passos. É o que um
optical flow precisa superar; no mosaico, mostra onde o eco está agora ao
lado de para onde cada backend o leva.

mesmo contrato dos backends (nwc_backend_comum: gera_nowcast) e mesmo
limiar de chuva -- o painel mostra o mesmo conjunto de pixels que os
backends recebem. NÃO é um backend: o oflMain o roda só para o desenho
(fora da verificação, do histórico e do código de saída). A persistência
da verificação (verify.json) usa o mesmo limiar (nwc_verify).

ft_intervalos_relativos (passo nominal) e ff_limiar_movimento_dbz são
aceitos pelo contrato e ignorados: a persistência não tem movimento.

2026.nov  mlabru  aceita ft_intervalos_relativos e ff_limiar_movimento_dbz
                  (contrato dos backends).

2026.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import typing

# numPy
import numpy as np

# peças comuns aos backends (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_backend_comum as obc

# -------------------------------------------------------------------------------------
def gera_nowcast(fnp_refletividade_dbz: np.ndarray, ft_radar: obc.GeometriaRadar,
                 fi_num_passos: int=6,
                 ff_limiar_dbz: float=obc.CF_LIMIAR_CHUVA_DBZ_PADRAO,
                 ft_intervalos_relativos: typing.Optional[tuple]=None,
                 ff_limiar_movimento_dbz: typing.Optional[float]=None) -> obc.ResultadoNowcast:
    """
    persistência: o último frame, com o limiar de chuva, em todos os passos.

    :param fnp_refletividade_dbz: um frame (2D) ou sequência (3D), em dBZ,
                                  do mais antigo para o mais novo
    :param ft_radar: posição do radar e raio do mapa
    :param fi_num_passos: número de passos
    :param ff_limiar_dbz: abaixo deste valor o pixel é "sem chuva"
    :param ft_intervalos_relativos: ignorado (sem movimento)
    :param ff_limiar_movimento_dbz: ignorado (sem movimento)

    :returns: ResultadoNowcast (None nas duas previsões se não há chuva)

    :raises ValueError: se a entrada não tiver nenhum valor válido
    """
    lnp_refletividade = obc.converte_frame_unico_em_sequencia(fnp_refletividade_dbz,
                                                              fi_num_copias=1)
    ldct_metadados = obc.monta_metadados(ft_radar, lnp_refletividade)
    obc.valida_refletividade(lnp_refletividade)

    lnp_ultimo_dbz = obc.aplica_limiar_de_chuva(lnp_refletividade[-1], ff_limiar_dbz)

    lnp_ultimo_mm_h = obc.substitui_invalidos_por_zero(obc.converte_dbz_para_mm_h(lnp_ultimo_dbz))

    if not obc.existe_chuva(lnp_ultimo_mm_h):
        return obc.ResultadoNowcast(None, None, ldct_metadados)

    lnp_previsao_dbz = np.stack([lnp_ultimo_dbz] * fi_num_passos)
    lnp_previsao_mm_h = np.stack([lnp_ultimo_mm_h] * fi_num_passos)

    return obc.ResultadoNowcast(lnp_previsao_dbz, lnp_previsao_mm_h, ldct_metadados)

# < the end >----------------------------------------------------------------------------
