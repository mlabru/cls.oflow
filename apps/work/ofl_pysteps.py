# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

ofl_pysteps

backend de nowcast que usa a biblioteca pySteps:

  1. estima o campo de movimento com o optical flow de Lucas-Kanade
     (usa todos os frames de entrada);
  2. extrapola o último frame ao longo desse movimento (método
     "extrapolation" do pySteps).

o contrato (gera_nowcast) e as peças comuns estão em nwc_backend_comum.

2026.nov  mlabru  limiar de movimento (ff_limiar_movimento_dbz, ver
                  obc.aplica_limiares): o movimento é estimado sobre o campo
                  >= limiar de movimento; só o campo >= limiar de chuva é
                  extrapolado. None/iguais = idêntico a antes.

2026.nov  mlabru  passo nominal: o campo de movimento do Lucas-Kanade (que
                  junta os vetores de todos os pares) é dividido pela
                  duração MÉDIA dos intervalos, em passos nominais
                  (ft_intervalos_relativos). Série regular = idêntico.

2026.nov  mlabru  não desenha mais os frames (ofl_desenho, no oflMain, com a
                  paleta comum aos três backends; antes, plot_precip_field
                  do pySteps).

2026.nov  mlabru  limiar de chuva (ff_limiar_dbz); o Lucas-Kanade passa a
                  rodar sobre a chuva transformada em dB (dB_transform), como
                  recomenda o pySteps -- em mm/h a distribuição assimétrica
                  apagava as feições fracas. A extrapolação continua em mm/h.

2026.out  mlabru  peças comuns movidas para ofl_backend_comum; entrada única
                  gera_nowcast(); o eixo do mapa é criado por nós e passado
                  ao pySteps (sem ele o pySteps baixava shapefiles Natural
                  Earth a cada frame); removido código comentado.

2025.nov  mlabru  initial version (Linux/Python)
"""
# < imports >----------------------------------------------------------------------------

# python library
import logging
import typing

# numPy
import numpy as np

# pySteps
import pysteps as ps

# peças comuns aos três backends (pacote cls_common, repo cls.common, via CLS_PYLIB)
import cls_common.nowcast.nwc_backend_comum as obc


# < constants >--------------------------------------------------------------------------

# o Lucas-Kanade do pySteps precisa de pelo menos 3 frames
CI_MINIMO_FRAMES = 3

# transformação em dB para o optical flow (pysteps dB_transform): abaixo de
# CF_CHUVA_MINIMA_DB_MM_H a chuva vale CF_VALOR_ZERO_DB -- os valores dos
# exemplos do pySteps (10*log10(0.1) = -10 dB; zero 5 dB abaixo)
CF_CHUVA_MINIMA_DB_MM_H = 0.1
CF_VALOR_ZERO_DB = -15.0

# < logging >----------------------------------------------------------------------------

# logger
M_LOG = logging.getLogger(__name__)
M_LOG.setLevel(logging.INFO)

# -------------------------------------------------------------------------------------
def transforma_chuva_em_db(fnp_chuva_mm_h: np.ndarray, fdct_metadados_mm_h: dict) -> np.ndarray:
    """
    chuva (mm/h) em dB, só para estimar o movimento: 10*log10(R), com
    CF_VALOR_ZERO_DB onde R < CF_CHUVA_MINIMA_DB_MM_H.

    :param fnp_chuva_mm_h: sequência em mm/h, sem NaN
    :param fdct_metadados_mm_h: metadados devolvidos pelo to_rainrate

    :returns: sequência em dB (o original não é alterado)
    """
    lnp_chuva_db, _ = ps.utils.transformation.dB_transform(fnp_chuva_mm_h, fdct_metadados_mm_h,
                                                           threshold=CF_CHUVA_MINIMA_DB_MM_H,
                                                           zerovalue=CF_VALOR_ZERO_DB)
    return lnp_chuva_db

# -------------------------------------------------------------------------------------
def converte_campo_de_movimento(ft_campos: obc.CamposComLimiar, fnp_chuva_mm_h: np.ndarray,
                                fdct_metadados: dict) -> np.ndarray:
    """
    o campo de movimento em mm/h (sem NaN). Com limiares iguais é o próprio
    campo de chuva, já convertido -- nada é recalculado.

    :param ft_campos: campos com os limiares (obc.aplica_limiares)
    :param fnp_chuva_mm_h: campo de chuva já convertido para mm/h
    :param fdct_metadados: metadados em dBZ (obc.monta_metadados)

    :returns: sequência em mm/h para o Lucas-Kanade
    """
    if ft_campos.movimento_dbz is ft_campos.chuva_dbz:
        return fnp_chuva_mm_h

    lnp_movimento_mm_h, _ = ps.utils.conversion.to_rainrate(ft_campos.movimento_dbz,
                                                            fdct_metadados)

    return obc.substitui_invalidos_por_zero(lnp_movimento_mm_h)

# -------------------------------------------------------------------------------------
def gera_nowcast(fnp_refletividade_dbz: np.ndarray, ft_radar: obc.GeometriaRadar,
                 fi_num_passos: int=6,
                 ff_limiar_dbz: float=obc.CF_LIMIAR_CHUVA_DBZ_PADRAO,
                 ft_intervalos_relativos: typing.Optional[tuple]=None,
                 ff_limiar_movimento_dbz: typing.Optional[float]=None) -> obc.ResultadoNowcast:
    """
    nowcast por optical flow de Lucas-Kanade + extrapolação (pySteps).

    fluxo:
      1. prepara e valida a entrada (frame único vira sequência de 3) e
         aplica os limiares (movimento e chuva);
      2. converte dBZ -> mm/h (conversão do pySteps); sem chuva, devolve
         previsão vazia (None);
      3. estima o movimento com todos os frames, sobre a chuva em dB;
      4. extrapola o último frame fi_num_passos adiante;
      5. converte a previsão para dBZ.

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

    # 2. dBZ -> mm/h pelo pySteps (devolve também os metadados em mm/h,
    #    necessários para a conversão de volta)
    lnp_chuva_mm_h, ldct_metadados_mm_h = ps.utils.conversion.to_rainrate(lt_campos.chuva_dbz,
                                                                          ldct_metadados)
    lnp_chuva_mm_h = obc.substitui_invalidos_por_zero(lnp_chuva_mm_h)

    if not obc.existe_chuva(lnp_chuva_mm_h):
        return obc.ResultadoNowcast(None, None, ldct_metadados)

    # 3. campo de movimento (vetores u, v por pixel), estimado sobre a chuva
    #    em dB, como recomenda o pySteps: em mm/h a distribuição muito
    #    assimétrica faz o Lucas-Kanade enxergar só os núcleos mais fortes
    lnp_chuva_db = transforma_chuva_em_db(converte_campo_de_movimento(lt_campos, lnp_chuva_mm_h,
                                                                      ldct_metadados),
                                          ldct_metadados_mm_h)

    lf_lucas_kanade = ps.motion.get_method("lucaskanade")
    lnp_vetores_movimento = lf_lucas_kanade(lnp_chuva_db)

    # o Lucas-Kanade junta os vetores de todos os pares: pixels por
    # intervalo médio -> pixels por passo nominal
    lt_intervalos = obc.normaliza_intervalos_relativos(ft_intervalos_relativos,
                                                       lnp_chuva_db.shape[0])
    lnp_vetores_movimento = lnp_vetores_movimento / float(np.mean(lt_intervalos))
    M_LOG.info("[✓] Campo de movimento (UV) estimado.")

    # 4. extrapolação a partir do último frame observado
    lf_extrapolacao = ps.nowcasts.get_method("extrapolation")
    lnp_previsao_mm_h = lf_extrapolacao(lnp_chuva_mm_h[-1], lnp_vetores_movimento,
                                        fi_num_passos)
    M_LOG.info(f"[✓] Nowcast concluído ({fi_num_passos} passos).")

    # 5. volta para dBZ
    lnp_previsao_dbz, _ = ps.utils.conversion.to_reflectivity(lnp_previsao_mm_h,
                                                              ldct_metadados_mm_h)

    return obc.ResultadoNowcast(lnp_previsao_dbz, lnp_previsao_mm_h, ldct_metadados)

# < the end >----------------------------------------------------------------------------
