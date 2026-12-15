# Centro Logístico de Simulação Meteorológica
# Copyright (c) 1995-2026, Instituto de Controle do Espaço Aéreo
#
# ofl_cfg.sh
# TODA a configuração do nowcast em um só lugar. Lido ("source") pelo
# ofl_common.sh -- nunca executado diretamente. Não liga "set -euo
# pipefail": quem faz o source já escolheu as próprias opções de shell.
#
# variáveis marcadas [env] podem ser trocadas por variável de ambiente
# (export antes de rodar, ou no cls.env da instalação, seção 25.oflow). As
# demais são fixas.
#
# ATENÇÃO: os nomes OFL_PATH, OFL_CATALOG_DB, OFL_CAPPI_DIR,
# OFL_AGE_MAX_SECS, OFL_TIMEOUT_SECS e OFL_VERIFY são usados pelo ambiente
# de teste (cls.test/tst_setup.sh). Não renomear.
#
# 2026.nov  mlabru  CLS_MAPA_CACHE exportada (= OFL_MAPA_CACHE): o cache do mapa é
#                   lido por cls_common.nowcast.nwc_mapa, comum com o 25.u-net
#
# 2026.nov  mlabru  sobreposições locais só pelo cls.env (saiu o ofl_env.sh)
#
# 2026.nov  mlabru  heartbeat OFL_RUN_OK_FILE e o limite OFL_CHECK_MAX_AGE_MIN
#                   (ofl_check.sh), como no 21.mvol
#
# 2026.nov  mlabru  cls_setup_pythonpath: pacote Python comum (cls_common)
#                   por CLS_PYLIB, no lugar dos symlinks apps/{dbase,radar,util}
#
# 2026.nov  mlabru  CLS_LIB obrigatória (passo 2): sai o symlink cls_common.sh
#                   da raiz do repo; sem cls.env/CLS_LIB, erro explícito
#
# 2026.nov  mlabru  - banco/CAPPIs compartilhados: sem sobreposição própria,
#                     vêm de CLS_DBASE_FILE/CLS_CAPPI_DIR (cls.env, sob
#                     CLS_ROOT) antes do padrão antigo
#
# 2026.nov  mlabru  - cls.env (CLS_ENV_FILE, padrão ~/.config/cls/cls.env)
#                     carregado antes dos padrões; cls_common.sh vem de
#                     CLS_LIB, com o symlink ao lado do script como reserva
#                   - prefixo met -> cls (cls_log, cls_check_test_env,
#                     CLS_ENV, CLS_TST_ROOT)
#
# 2026.nov  mlabru  OFL_OPENCV_TEXTURA_MINIMA (máscara de confiança do fluxo do
#                   opencv, padrão 2)
#
# 2026.nov  mlabru  OFL_LIMIAR_MOVIMENTO_DBZ (limiar do campo de movimento,
#                   padrão 20 dBZ)
#
# 2026.nov  mlabru  OFL_OPENCV_PARES_FLUXO (média do movimento do opencv)
#
# 2026.nov  mlabru  OFL_LIMIAR_CHUVA_DBZ (limiar de chuva, padrão 36 dBZ)
#
# 2026.nov  mlabru  OFL_SAIDA_SEM_SERIE_VALIDA (modo operacional do oflMain.py)
#
# 2026.nov  mlabru  a lib comum agora se chama cls_common.sh (era
#                   met_common.sh, que não está mais no repositório)
#
# 2026.out  mlabru  OFL_GIF_MOSAICO/OFL_GIFS_POR_PAR (GIF montado por par)
#
# 2026.out  mlabru  - normalização com 21.mvol/27.nowcast: cabeçalho comum,
#                     sem shebang (só "sourceado")
#
#                   - reorganizado por seções; GI_AGE_MAX_SECS virou
#                     OFL_AGE_MAX_SECS (um só nome para a mesma
#                     configuração); GI_NUM_WORKERS -> OFL_MAX_PARES_EM_PARALELO;
#                     OFL_ERR_GIF -> OFL_GIF_SEM_PREVISAO; HOST -> OFL_HOST
#
#                   - removidos os restos do daemon (ofl_daemon.sh):
#                     OFL_PROC_QUEUE, GS_SHUTDOWN_FILE, GI_WATCH_INTERVAL_SECS
#
#                   - trava via cls_check_test_env (met_common.sh, symlink
#                     para 04.dvl/bash), comum aos projetos cls
#
#                   - OFL_PATH/idade máxima sobreponíveis por env var,
#                     OFL_LIB_DIR (código) separado de OFL_PATH (dados),
#                     OFL_TIMEOUT_SECS, OFL_VERIFY e trava do ambiente de
#                     teste (CLS_ENV=test, cls.test). OFL_MAPA_CACHE
#                     (cache das feições do mapa) dentro da árvore de dados.
#
# 2026.ago  mlabru  initial version (Bash/Linux)

# depends on: bash, cls_common.sh
# shellcheck shell=bash

# < código >---------------------------------------------------------------------------

# diretório do código (este repositório): os apps/*.py rodam sempre daqui
OFL_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ambiente da instalação (cls.env: CLS_LIB e sobreposições), carregado
# antes dos padrões abaixo; "set -a" exporta para os programas Python.
# Precedência: ambiente do processo > cls.env > padrões deste arquivo (ver
# cls.common/etc/cls.env.example)
CLS_ENV_FILE="${CLS_ENV_FILE:-${HOME:-}/.config/cls/cls.env}"
if [ -r "${CLS_ENV_FILE}" ]; then set -a; source "${CLS_ENV_FILE}"; set +a; fi

# nome desta máquina (só para o log)
OFL_HOST=$(hostname)

# < árvore de dados >------------------------------------------------------------------
#
#   ${OFL_PATH}/
#     logs/               ofl_main.log, ofl_main.err
#     data/assets/        no_cast.gif (GIF de "sem previsão")
#     data/output/        <R>_<A>_now_<backend>.gif, _prv_, <R>_<A>_verify.jsonl
#     data/state/         locks, marcadores last_input_<R>_<A> e (OFL_VERIFY)
#                         hist_<R>_<A>/ (previsões guardadas para a
#                         verificação tardia, ver apps/work/ofl_historico.py)
#     data/temp/          saída do oflMain.py, apagada depois do GIF
#     data/cache/mapa/    cache das feições do mapa (ofl_mapa.py)

# [env] raiz dos dados
OFL_PATH="${OFL_PATH:-/home/${USER:-$(id -un)}/Public/oflw}"

# logs
OFL_LOGS="${OFL_PATH}/logs"

OFL_LOG_APP="${OFL_LOGS}/ofl_main.log"
OFL_LOG_ERR="${OFL_LOGS}/ofl_main.err"

# limite de tamanho de cada log (10 MB) antes de rotacionar. O nome
# GI_LOG_MAX_SIZE é lido pelo check_log_size do cls_common.sh: não renomear.
GI_LOG_MAX_SIZE=$((10 * 1024 * 1024))

# subdiretórios de data/
OFL_BASE="${OFL_PATH}/data"
OFL_ASSETS="${OFL_BASE}/assets"
OFL_OUT="${OFL_BASE}/output"
OFL_STATE="${OFL_BASE}/state"
OFL_TEMP="${OFL_BASE}/temp"

# [env] cache das feições do mapa. Exportado porque quem o lê são os
# processos Python: cls_common.nowcast.nwc_mapa lê CLS_MAPA_CACHE, que vem daqui
# (o mesmo código serve o 25.u-net, com UNT_MAPA_CACHE)
export OFL_MAPA_CACHE="${OFL_MAPA_CACHE:-${OFL_BASE}/cache/mapa}"
export CLS_MAPA_CACHE="${OFL_MAPA_CACHE}"

# < entrada: catálogo e CAPPIs do 27.nowcast >-----------------------------------------

# [env] catálogo SQLite (só lido, nunca gravado)
# (ordem: OFL_* > CLS_DBASE_FILE/CLS_CAPPI_DIR do cls.env > padrão)
OFL_CATALOG_DB="${OFL_CATALOG_DB:-${CLS_DBASE_FILE:-${OFL_BASE}/dbase/catalog.db}}"

# [env] raiz dos CAPPIs (.npy)
OFL_CAPPI_DIR="${OFL_CAPPI_DIR:-${CLS_CAPPI_DIR:-${OFL_BASE}/cappi}}"

# [env] espera máxima (ms) por um lock do catálogo nas consultas sqlite3:
# o 27.nowcast grava no catálogo enquanto lemos, e sem isso o sqlite3 falha na
# hora com "database is locked"
OFL_DB_TIMEOUT_MS="${OFL_DB_TIMEOUT_MS:-10000}"

# < execução >-------------------------------------------------------------------------

# [env] virtualenv com as bibliotecas dos backends (opencv, pysteps,
# cartopy, ...) -- o mesmo do 27.nowcast. Sem ele, usa o python3 do sistema.
OFL_VENV="${OFL_VENV:-${HOME:-/home/$(id -un)}/.venv}"

# [env] idade máxima (s) do volume observado mais novo de um par: mais
# velho que isso, o par é ignorado (2 horas). 0 = sem limite (replay de dados antigos em teste).
OFL_AGE_MAX_SECS="${OFL_AGE_MAX_SECS:-$((2 * 60 * 60))}"

# [env] tempo máximo (s) de cada chamada a oflMain.py e a oflMakGIF.py
OFL_TIMEOUT_SECS="${OFL_TIMEOUT_SECS:-60}"

# [env] limiar de chuva (dBZ): abaixo dele o pixel não entra no optical
# flow nem na extrapolação (oflMain.py --limiar-dbz). 36 dBZ (~6,5 mm/h)
# deixa só os núcleos convectivos; <= -32 desliga (comportamento anterior)
OFL_LIMIAR_CHUVA_DBZ="${OFL_LIMIAR_CHUVA_DBZ:-36}"

# [env] limiar do campo de MOVIMENTO (dBZ): o optical flow é estimado sobre
# os pixels >= ele (o campo amplo, mais estável que os núcleos); só os >=
# OFL_LIMIAR_CHUVA_DBZ são extrapolados (oflMain.py --limiar-movimento-dbz).
# Igual a OFL_LIMIAR_CHUVA_DBZ = um limiar só (comportamento anterior).
OFL_LIMIAR_MOVIMENTO_DBZ="${OFL_LIMIAR_MOVIMENTO_DBZ:-20}"

# [env] backend opencv: quantos pares de frames consecutivos entram na média
# (ponderada 1:2:3, o mais recente pesa mais) do movimento. 3 = todos os
# pares das 4 entradas; 1 = só o último par (comportamento até 2026.nov).
# Exportada: o oflMain.py e os processos dos backends a herdam.
export OFL_OPENCV_PARES_FLUXO="${OFL_OPENCV_PARES_FLUXO:-3}"

# [env] backend opencv: textura mínima (tons de cinza por pixel) para o fluxo
# de Farnebäck de um pixel ser confiável; abaixo dela (eco fraco e liso,
# onde ele devolve ~0) o fluxo vem dos vizinhos confiáveis. 0 = só a
# máscara de eco (comportamento até 2026.nov). Exportada, como a anterior.
export OFL_OPENCV_TEXTURA_MINIMA="${OFL_OPENCV_TEXTURA_MINIMA:-2}"

# [env] true = verifica o nowcast (oflMain.py --verify: no modo operacional,
# as previsões das passadas anteriores, leads +1..+6, contra o volume mais
# novo) e acumula o resultado em data/output/<R>_<A>_verify.jsonl
OFL_VERIFY="${OFL_VERIFY:-false}"

# quantos pares radar/alcance o ofl_run.sh processa ao mesmo tempo
OFL_MAX_PARES_EM_PARALELO=3

# lock de instância: impede duas execuções do ofl_run.sh ao mesmo tempo
# (o cron disparou de novo antes da anterior terminar)
OFL_INSTANCE_LOCK="${OFL_STATE}/.ofl.lock"

# heartbeat: último sucesso do ofl_run.sh (cls_heartbeat), conferido pelo
# ofl_check.sh (monitoramento). Um cron parado, ou que só falha, deixa o
# heartbeat envelhecer além de OFL_CHECK_MAX_AGE_MIN
OFL_RUN_OK_FILE="${OFL_STATE}/ofl_run.ok"

# [env] idade máxima (min) do heartbeat antes do ofl_check.sh dar CRITICAL
# (padrão: 30 = seis execuções perdidas do */5 do crontab)
OFL_CHECK_MAX_AGE_MIN="${OFL_CHECK_MAX_AGE_MIN:-30}"

# < backends e GIFs >------------------------------------------------------------------

# backends de nowcast -- os mesmos nomes de apps/oflMain.py
# (MDCT_MODULOS_BACKEND) e dos subdiretórios que ele grava. A lista é fixa
# porque, se o oflMain.py falhar antes de criar qualquer subdiretório, ainda
# é preciso saber quais GIFs marcar como "sem previsão". Ao adicionar um
# backend no oflMain.py, adicioná-lo aqui também.
OFL_BACKENDS=(opencv pysteps rainymotion)

# GIF montado (backends lado a lado, horário de referência/passo carimbado):
# <R>_<A>_now_mosaico.gif. O nome casa com oflMakGIF.CS_NOME_MOSAICO.
OFL_GIF_MOSAICO="mosaico"

# todos os GIFs de um par (um por backend + o montado): rotação now -> prv e
# aviso de "sem previsão" valem para todos
OFL_GIFS_POR_PAR=("${OFL_BACKENDS[@]}" "${OFL_GIF_MOSAICO}")

# código de saída do oflMain.py para "sem série de entrada válida" (buraco
# na série; oflMain.CI_SAIDA_SEM_SERIE_VALIDA): não é erro, avança o marcador
OFL_SAIDA_SEM_SERIE_VALIDA=2

# GIF mostrado no lugar de um backend que não gerou previsão (em OFL_ASSETS)
OFL_GIF_SEM_PREVISAO="no_cast.gif"

# < trava do ambiente de teste >-------------------------------------------------------

# cls_check_test_env, cls_log e check_log_size (cls_common.sh: de CLS_LIB,
# do cls.env; comum aos projetos cls)
# CLS_LIB (cls.env) é obrigatória: sem ela não há cls_common.sh -- falha
# aqui, com a causa, em vez de num "command not found" mais adiante
if [ ! -r "${CLS_LIB:-}/cls_common.sh" ]; then
    echo "[error]: CLS_LIB='${CLS_LIB:-}' sem cls_common.sh; defina-a no cls.env (${CLS_ENV_FILE:-~/.config/cls/cls.env})" >&2
    exit 1
fi
source "${CLS_LIB}/cls_common.sh"

# com CLS_ENV=test, nenhum destes caminhos pode apontar para fora de
# CLS_TST_ROOT -- um env.sh incompleto gravaria nos dados de produção. Roda
# já no source, antes de qualquer mkdir/log/lock de quem importou.
cls_check_test_env "${OFL_PATH}" "${OFL_CATALOG_DB}" "${OFL_CAPPI_DIR}" \
                   "${OFL_MAPA_CACHE}" || exit 1

# < pacote Python comum >--------------------------------------------------------------

# cls_common (dbase, radar, util; CLS_PYLIB no cls.env) no PYTHONPATH,
# exportado para todo programa Python chamado daqui (cls_common.sh)
cls_setup_pythonpath || exit 1

# < the end >--------------------------------------------------------------------------
