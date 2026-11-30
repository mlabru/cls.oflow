# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

ofl_rainymotion

backend de nowcast que usa o modelo Dense do rainymotion: optical flow
denso (DIS, do OpenCV) + advecção semi-Lagrangiana, feitos internamente
pelo próprio modelo.

o rainymotion não é instalável via pip/conda e está copiado em
apps/rainymotion/ (ver as marcas [25.oflow] lá). O contrato (gera_nowcast)
e as peças comuns estão em nwc_backend_comum.

2026.nov  mlabru  limiar de movimento (ff_limiar_movimento_dbz, ver
                  obc.aplica_limiares): o movimento é estimado sobre o campo
                  >= limiar de movimento; só o campo >= limiar de chuva é
                  extrapolado. None/iguais = idêntico a antes.

2026.nov  mlabru  passo nominal: o Dense só usa o ÚLTIMO par de frames; o
                  fluxo é dividido pela duração desse intervalo, em passos
                  nominais (Dense.escala_fluxo, [25.oflow]). Série regular
                  = idêntico.

2026.nov  mlabru  não desenha mais os frames (ofl_desenho, no oflMain).

2026.nov  mlabru  Dense configurado com DIS PRESET_MEDIUM (o padrão FAST
                  subestimava a velocidade em ~5%) e interpolação "nearest"
                  (o IDW misturava o eco advectado com os pixels sem eco que
                  ficaram no lugar). Eco sintético em translação pura, CSI36
                  +1..+6: 0,91..0,66 -> 1,00..0,94.

2026.nov  mlabru  limiar de chuva (ff_limiar_dbz).

2026.out  mlabru  peças comuns movidas para ofl_backend_comum; entrada única
                  gera_nowcast(); nomes descritivos.

2026.ago  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import logging
import typing

# numPy
import numpy as np

# openCV (presets do DIS)
import cv2

# rainymotion
from rainymotion.models import Dense

# peças comuns aos três backends (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_backend_comum as obc


# < constants >--------------------------------------------------------------------------

# o modelo Dense precisa de pelo menos 2 frames para estimar o movimento
CI_MINIMO_FRAMES = 2

# configuração do modelo Dense (ver executa_modelo_dense):
#   - preset do optical flow DIS: o padrão do OpenCV (FAST) subestimava a
#     velocidade do eco em ~5%; MEDIUM acerta, a ~6 ms por campo 200x200;
#   - interpolação dos pixels advectados de volta à grade: "nearest". O
#     "idw" (padrão) média os 4 vizinhos mais próximos e mistura o eco que
#     chegou com os pixels sem eco que ficaram parados no lugar.
CI_DIS_PRESET = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
CS_INTERPOLACAO = "nearest"

# < logging >----------------------------------------------------------------------------

# logger
M_LOG = logging.getLogger(__name__)
M_LOG.setLevel(logging.INFO)

# -------------------------------------------------------------------------------------
def executa_modelo_dense(fnp_chuva_mm_h: np.ndarray, fi_num_passos: int,
                         ff_intervalo_ultimo_par: float=1.0,
                         fnp_campo_advectado: typing.Optional[np.ndarray]=None) -> np.ndarray:
    """
    roda o modelo Dense do rainymotion.

    :param fnp_chuva_mm_h: sequência em mm/h (frames, linhas, colunas), sem NaN
    :param fi_num_passos: número de passos a prever

    :returns: previsão em mm/h (fi_num_passos, linhas, colunas)
    """
    lmodelo_dense = Dense()
    lmodelo_dense.input_data = fnp_chuva_mm_h
    lmodelo_dense.lead_steps = fi_num_passos
    lmodelo_dense.dis_preset = CI_DIS_PRESET
    lmodelo_dense.interpolation = CS_INTERPOLACAO

    # o Dense mede o fluxo só no último par: pixels por intervalo -> pixels
    # por passo nominal
    lmodelo_dense.escala_fluxo = 1.0 / ff_intervalo_ultimo_par

    # o fluxo é calculado sobre fnp_chuva_mm_h; o campo levado por ele pode
    # ser outro (o de chuva, quando o movimento usa um limiar mais baixo)
    lmodelo_dense.campo_advectado = fnp_campo_advectado

    return lmodelo_dense.run()

# -------------------------------------------------------------------------------------
def gera_nowcast(fnp_refletividade_dbz: np.ndarray, ft_radar: obc.GeometriaRadar,
                 fi_num_passos: int=6,
                 ff_limiar_dbz: float=obc.CF_LIMIAR_CHUVA_DBZ_PADRAO,
                 ft_intervalos_relativos: typing.Optional[tuple]=None,
                 ff_limiar_movimento_dbz: typing.Optional[float]=None) -> obc.ResultadoNowcast:
    """
    nowcast pelo modelo Dense do rainymotion.

    fluxo:
      1. prepara e valida a entrada (frame único vira sequência de 2) e
         aplica os limiares (movimento e chuva);
      2. converte dBZ -> mm/h; sem chuva, devolve previsão vazia (None);
      3. roda o modelo (movimento + advecção) fi_num_passos adiante;
      4. converte a previsão para dBZ.

    :param fnp_refletividade_dbz: um frame (2D) ou sequência (3D), em dBZ,
                                  do mais antigo para o mais novo
    :param ft_radar: posição do radar e raio do mapa
    :param fi_num_passos: número de passos a prever
    :param ff_limiar_dbz: abaixo deste valor o pixel é "sem chuva" (ver
                          obc.aplica_limiar_de_chuva)
    :param ft_intervalos_relativos: duração de cada intervalo entre entradas,
                                    em passos nominais (None = série regular)
    :param ff_limiar_movimento_dbz: o movimento é estimado sobre os pixels
                                    >= este valor (None = ff_limiar_dbz; ver
                                    obc.aplica_limiares)

    :returns: ResultadoNowcast (previsão em dBZ e mm/h, ou None se sem chuva)

    :raises ValueError: se a entrada não tiver nenhum valor válido
    """
    # 1. entrada
    lnp_refletividade = obc.converte_frame_unico_em_sequencia(fnp_refletividade_dbz,
                                                              fi_num_copias=CI_MINIMO_FRAMES)
    ldct_metadados = obc.monta_metadados(ft_radar, lnp_refletividade)
    obc.valida_refletividade(lnp_refletividade)

    # campo do movimento (>= limiar de movimento) e campo extrapolado
    # (>= limiar de chuva); o mesmo array se os limiares forem iguais
    lt_campos = obc.aplica_limiares(lnp_refletividade, ff_limiar_dbz, ff_limiar_movimento_dbz)

    # 2. dBZ -> mm/h
    lnp_chuva_mm_h = obc.substitui_invalidos_por_zero(
                         obc.converte_dbz_para_mm_h(lt_campos.chuva_dbz))

    if not obc.existe_chuva(lnp_chuva_mm_h):
        return obc.ResultadoNowcast(None, None, ldct_metadados)

    # 3. movimento + extrapolação (tudo dentro do modelo Dense)
    lt_intervalos = obc.normaliza_intervalos_relativos(ft_intervalos_relativos,
                                                       lnp_chuva_mm_h.shape[0])

    lnp_movimento_mm_h = lnp_chuva_mm_h
    if lt_campos.movimento_dbz is not lt_campos.chuva_dbz:
        lnp_movimento_mm_h = obc.substitui_invalidos_por_zero(
                                 obc.converte_dbz_para_mm_h(lt_campos.movimento_dbz))

    # o fluxo vem do campo de movimento; o advectado é o último campo de chuva
    lnp_previsao_mm_h = executa_modelo_dense(lnp_movimento_mm_h, fi_num_passos,
                                             lt_intervalos[-1], lnp_chuva_mm_h[-1])
    M_LOG.info(f"[✓] Campo de movimento estimado e nowcast concluído ({fi_num_passos} passos).")

    # 4. volta para dBZ
    lnp_previsao_dbz = obc.converte_mm_h_para_dbz(lnp_previsao_mm_h)

    return obc.ResultadoNowcast(lnp_previsao_dbz, lnp_previsao_mm_h, ldct_metadados)

# < the end >----------------------------------------------------------------------------
