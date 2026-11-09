# -*- coding: utf-8 -*-
"""
Centro Logístico de Simulação Meteorológica
Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo

ofl_desenho
desenho dos frames PNG de uma previsão: mapa + refletividade + feições
geográficas + grade lat/lon + marcador do radar.

os backends só calculam (ofl_backend_comum: contrato gera_nowcast); quem
desenha é o oflMain.executa_backend, com ESTA função, para todos. Assim os
painéis do mosaico (oflMakGIF) têm a mesma paleta, a mesma faixa de dBZ e o
mesmo layout, e diferem só no campo previsto.

2026.nov  mlabru  extraído de ofl_backend_comum: os backends não desenham
                  mais. Paleta única (antes o pysteps desenhava com o
                  plot_precip_field dele, com outra paleta e outra escala).
"""
# < imports >----------------------------------------------------------------------------

# python library
import logging

# numPy
import numpy as np

# matplotlib
import matplotlib.pyplot as plt

# cartopy
import cartopy.crs as ccrs

# geometria do radar e caixa do mapa
import work.ofl_backend_comum as obc

# mapa (feições recortadas uma vez por extensão)
import work.ofl_mapa as om

# < constants >--------------------------------------------------------------------------

# faixa de refletividade exibida nos mapas: abaixo do mínimo o pixel fica
# transparente (ruído/chuva insignificante), acima do máximo satura a cor
CF_DBZ_MIN_EXIBIDO = 10.0
CF_DBZ_MAX_EXIBIDO = 65.0

# paleta de cores dos mapas de refletividade (a mesma em todos os painéis)
CS_PALETA_CORES = "turbo"

# tamanho da figura (polegadas) e resolução: 10x8 pol a 100 dpi = 1000x800
# px, já acima dos 800x600 do GIF (util/utl_gifs.GIF_SIZE). Mais dpi só
# gastaria tempo gerando pixels que o GIF descarta.
CT_TAMANHO_FIGURA_POL = (10, 8)
CI_PLOT_DPI = 100

# < logging >----------------------------------------------------------------------------

# logger
M_LOG = logging.getLogger(__name__)
M_LOG.setLevel(logging.INFO)

# < desenho >----------------------------------------------------------------------------

def esconde_valores_baixos(fnp_campo_dbz: np.ndarray) -> np.ndarray:
    """
    devolve uma cópia do campo com NaN abaixo de CF_DBZ_MIN_EXIBIDO, para que
    esses pixels fiquem transparentes no mapa (só o eco relevante aparece).

    :param fnp_campo_dbz: campo em dBZ (2D)

    :returns: cópia pronta para desenhar
    """
    lnp_campo_exibido = np.copy(fnp_campo_dbz)
    lnp_campo_exibido[lnp_campo_exibido < CF_DBZ_MIN_EXIBIDO] = np.nan

    return lnp_campo_exibido

# -------------------------------------------------------------------------------------
def desenha_campo(fax, fnp_campo_exibido: np.ndarray, ft_caixa: obc.CaixaGeografica,
                  fs_titulo: str) -> None:
    """
    pinta a refletividade no mapa (imshow, paleta CS_PALETA_CORES, escala
    fixa CF_DBZ_MIN_EXIBIDO..CF_DBZ_MAX_EXIBIDO) com a barra de cores.

    :param fax: eixo Cartopy (GeoAxes) já criado
    :param fnp_campo_exibido: campo em dBZ, com NaN onde não deve ser pintado
    :param ft_caixa: limites do mapa em graus
    :param fs_titulo: título do frame
    """
    limagem = fax.imshow(fnp_campo_exibido, origin="lower",
                         extent=ft_caixa.como_extensao(),
                         transform=ccrs.PlateCarree(), cmap=CS_PALETA_CORES,
                         vmin=CF_DBZ_MIN_EXIBIDO, vmax=CF_DBZ_MAX_EXIBIDO)

    plt.colorbar(limagem, ax=fax, label="dBZ", shrink=0.8)
    fax.set_title(fs_titulo)

# -------------------------------------------------------------------------------------
def salva_um_frame(fnp_campo_dbz: np.ndarray, ft_radar: obc.GeometriaRadar,
                   fs_titulo: str, fs_arquivo_png: str) -> None:
    """
    monta e grava um frame PNG: mapa + refletividade + feições geográficas
    + grade lat/lon + marcador do radar.

    :param fnp_campo_dbz: campo em dBZ (2D)
    :param ft_radar: posição do radar e raio do mapa
    :param fs_titulo: título do frame
    :param fs_arquivo_png: caminho do PNG a gravar
    """
    lt_caixa = obc.calcula_caixa_geografica(ft_radar)

    # figura e eixo de mapa (projeção lat/lon simples)
    lfigura = plt.figure(figsize=CT_TAMANHO_FIGURA_POL)
    leixo = plt.axes(projection=ccrs.PlateCarree())
    leixo.set_extent(lt_caixa.como_extensao(), crs=ccrs.PlateCarree())

    # campo de refletividade
    desenha_campo(leixo, esconde_valores_baixos(fnp_campo_dbz), lt_caixa, fs_titulo)

    # fronteiras, costa e estados
    om.desenha_feicoes_geograficas(leixo, tuple(lt_caixa))

    # grade de latitude/longitude
    leixo.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)

    # cruz vermelha na posição do radar
    leixo.plot(ft_radar.longitude, ft_radar.latitude, "r+", markersize=10, label="Radar")

    # grava sem bordas brancas e libera a memória da figura
    plt.savefig(fs_arquivo_png, dpi=CI_PLOT_DPI, bbox_inches="tight")
    plt.close(lfigura)

# -------------------------------------------------------------------------------------
def salva_frames_da_previsao(fnp_previsao_dbz: np.ndarray, ft_radar: obc.GeometriaRadar,
                             fs_nome_backend: str, fi_passo_minutos: int,
                             fs_prefixo_saida: str) -> None:
    """
    grava um PNG por passo previsto: <fs_prefixo_saida>_01.png, _02.png, ...

    :param fnp_previsao_dbz: previsão em dBZ (num_passos, linhas, colunas)
    :param ft_radar: posição do radar e raio do mapa
    :param fs_nome_backend: nome mostrado no título (ex.: "opencv")
    :param fi_passo_minutos: minutos entre passos (para o título "+NN min")
    :param fs_prefixo_saida: caminho + prefixo dos arquivos PNG
    """
    li_num_passos = fnp_previsao_dbz.shape[0]

    for li_passo in range(1, li_num_passos + 1):
        ls_titulo = (f"Nowcast +{li_passo * fi_passo_minutos} min "
                     f"(Raio {ft_radar.raio_mapa_km:g}km) [{fs_nome_backend}]")

        ls_arquivo_png = f"{fs_prefixo_saida}_{li_passo:02d}.png"

        # o passo N está na posição N-1 do array
        salva_um_frame(fnp_previsao_dbz[li_passo - 1], ft_radar, ls_titulo, ls_arquivo_png)

    M_LOG.info(f"[✓] Imagens salvas com prefixo '{fs_prefixo_saida}_*.png'.")

# < the end >----------------------------------------------------------------------------
