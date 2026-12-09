# cls.oflow

**Nowcasting por fluxo óptico**: previsão de curtíssimo prazo (até +60 min) da refletividade dos radares meteorológicos, a partir de CAPPIs prontos, para um painel de exibição.

A entrada são os CAPPIs gerados pelo **27.nowcast** (`nwcConvert` → `nwcInterpolate` → `nwcSequences`): arrays float32 em dBZ, um nível (3000 m), 1 km/px, `<cappi_dir>/<preset>/<R>_<A>/<R>_<A>_<timestamp>.npy`, catalogados no `catalog.db`. O oflow **não lê `.mvol` nem baixa nada**, e abre o catálogo **só para leitura**. No CAPPI, `-9999` é fora da cobertura do radar (vira NaN) e `-32` é coberto, sem eco.

A cada execução (cron, a cada 5 min), para cada par radar/alcance com volume novo, o pipeline:

1. pega os 4 últimos CAPPIs **observados** e prontos do par (tabela `cappi_products`) e confere o espaçamento (600 ± 180 s). Série com falha ou volume faltando → "sem previsão" (não é erro);

2. roda os três backends em paralelo, um processo para cada: **opencv** (Farnebäck + advecção semi-Lagrangiana), **pysteps** (Lucas-Kanade + extrapolação) e **rainymotion** (`Dense`, fluxo DIS). Cada um estima o movimento sobre o campo ≥ 20 dBZ e advecta só a chuva ≥ 36 dBZ (núcleos convectivos), em 6 passos de 10 min. A **persistência** (o último CAPPI repetido) entra como painel de comparação;

3. desenha um quadro por passo (mapa cartopy, paleta única de 10 a 65 dBZ) e monta um GIF por backend e o **mosaico** (persistência + os três backends lado a lado, com faixa de horário);

4. com `OFL_VERIFY=true`, guarda a previsão e, quando os volumes observados chegam, verifica as previsões de +10 a +60 min (POD/FAR/CSI, FSS, MAE/bias, contra a persistência), acumulando em `<R>_<A>_verify.jsonl`.

Os GIFs são escritos de forma atômica; um par sem previsão recebe o `no_cast.gif`.

## Arquivos

- `ofl_run.sh` - ponto de entrada (cron): trava de instância (`flock -n`), venv, a varredura dos pares (até 3 em paralelo, cada um com sua trava) e o heartbeat
- `ofl_check.sh` - verificação externa: idade do heartbeat do `ofl_run.sh`, numa linha no estilo Nagios
- `ofl_common.sh` - só funções: `log`, consultas ao catálogo (`sqlite3 -readonly`), marcador da última entrada processada, `executa_optical_flow`, rotação e preenchimento dos GIFs, `processa_par`
- `ofl_cfg.sh` - só variáveis (todas `OFL_*`): caminhos, catálogo, limiares, backends, venv, e a trava `CLS_ENV=test`
- `apps/` - os programas:
  - `oflMain.py`: série de CAPPIs → previsões dos backends (`.npy` + PNGs), `referencia.json`, `verify.json`
  - `oflMakGIF.py`: PNGs de uma execução → GIF por backend + mosaico
  - `oflListSeq.py`: diagnóstico, diz se cada par está pronto para o nowcast (não gera nada)
  - `oflResVerif.py`: resumo da verificação acumulada (`*_verify.jsonl`), com intervalos de confiança por bootstrap
- `apps/work/` - os backends, importados como `import work.ofl_xxx`; todos expõem o mesmo `gera_nowcast(...)` e só calculam (não gravam nem desenham):
  - `ofl_opencv.py`, `ofl_pysteps.py`, `ofl_rainymotion.py`
  - `ofl_persistencia.py`: o painel de persistência (não é backend: fica fora da verificação e do código de saída)
- `apps/rainymotion/` - cópia vendorizada do rainymotion (MIT; não se instala por pip/conda). As alterações locais estão marcadas `[25.oflow]`
- `data/assets/` - `no_cast.gif`/`no_cast.png`, o quadro "sem previsão"
- `test/` - testes (pytest)

O catálogo, a verificação, o histórico de previsões, o desenho, o mapa, o GIF e o diagnóstico são **compartilhados com o 25.u-net**: ficam uma vez só no pacote `cls_common.nowcast` (`nwc_catalog`, `nwc_verify`, `nwc_historico`, `nwc_backend_comum`, `nwc_desenho`, `nwc_mapa`, `nwc_makgif`, `nwc_listseq`). Alterar um deles altera o u-net também.

`cls_common.sh` (log, rotação, heartbeat, guarda de ambiente de teste) e o pacote Python `cls_common` vêm do repo `cls.common`, pelo `CLS_LIB`/`CLS_PYLIB` do `cls.env` da instalação.

O guia de manutenção (`.doc/guia_manutencao.md`), as decisões (`.doc/DECISOES.md`) e o `CLAUDE.md` descrevem o fluxo, os contratos, o mapa do código e as armadilhas.

## Dependências

`bash`, coreutils (inclusive `timeout`), `flock` e `sqlite3`.

Python 3 com numpy, scipy, opencv (`cv2`), matplotlib, cartopy e Pillow; pysteps para o backend pysteps (sem ele, o backend é descartado com um aviso e os seus testes são pulados). Não há `requirements.txt`: o `ofl_run.sh` ativa o venv `OFL_VENV` (padrão `~/.venv`, o mesmo do 27.nowcast).

O 27.nowcast rodando na mesma máquina: é ele que grava o `catalog.db` e os CAPPIs.

Para os testes: pytest, e o checkout de `cls.common` (variável `CLS_LIB` ou o diretório irmão).

## Instalação

1. Clone o repo e o `cls.common`. Copie `cls.common/etc/cls.env.example` para `~/.config/cls/cls.env` (ou aponte `CLS_ENV_FILE`) e defina `CLS_LIB` e `CLS_PYLIB`. Sem `CLS_LIB`, os scripts param com erro.

2. Ajuste `ofl_cfg.sh` se preciso (as variáveis `[env]` podem ser sobrescritas). Os caminhos de execução derivam de `OFL_PATH` (padrão `/home/<usuário>/Public/oflw`); o catálogo é `OFL_CATALOG_DB` e os CAPPIs `OFL_CAPPI_DIR` (padrão: `CLS_DBASE_FILE`/`CLS_CAPPI_DIR` do `cls.env`). O ambiente e o `cls.env` têm precedência.

3. Crontab:

   ```
   */5 * * * * bash <repo>/ofl_run.sh
   */10 * * * * bash <repo>/ofl_check.sh > /dev/null || <notificar>
   ```

   O `<notificar>` é o canal da casa (e-mail, Nagios, …); o projeto não tem um. Se a execução anterior ainda estiver rodando, a nova sai com 0 sem fazer nada.

Parâmetros principais (no `cls.env` ou no ambiente):

| Variável | Padrão | |
|---|---|---|
| `OFL_LIMIAR_CHUVA_DBZ` | 36 | chuva advectada (abaixo → sem chuva) |
| `OFL_LIMIAR_MOVIMENTO_DBZ` | 20 | campo em que o movimento é estimado |
| `OFL_AGE_MAX_SECS` | 7200 | idade máxima da última entrada (`0` = sem limite) |
| `OFL_TIMEOUT_SECS` | 60 | timeout do `oflMain.py` por par |
| `OFL_VERIFY` | false | guarda e verifica as previsões |
| `OFL_OPENCV_PARES_FLUXO` | 3 | pares de quadros no fluxo do opencv (`1` = só o último) |
| `OFL_OPENCV_TEXTURA_MINIMA` | 2 | textura mínima para confiar no fluxo do opencv (`0` = desliga) |

## Saídas (`$OFL_PATH/data/`)

- `output/<R>_<A>_now_<backend>.gif`, `<R>_<A>_prv_<backend>.gif`: animação atual e anterior de cada backend (`opencv`, `pysteps`, `rainymotion`) e do mosaico (`mosaico`);
- `output/<R>_<A>_verify.jsonl`: uma linha por execução verificada (`por_lead` com os escores de +10 a +60 min), entrada do `oflResVerif.py`;
- `state/last_input_<R>_<A>`: a última entrada processada do par;
- `state/hist_<R>_<A>/`: as previsões guardadas para a verificação adiada (com `OFL_VERIFY=true`);
- `state/ofl_run.ok`: heartbeat do último sucesso do `ofl_run.sh`, lido pelo `ofl_check.sh`;
- `temp/<R>_<A>/`: área de trabalho de uma execução (`<backend>/` com PNGs e `.npy`, `referencia.json`, `verify.json`), apagada depois dos GIFs;
- `cache/mapa/`: cache das feições do mapa.

Os logs ficam em `$OFL_PATH/logs/` (`ofl_main.log`, o fluxo, e `ofl_main.err`, o stderr dos programas), com rotação em 10 MB.

`ofl_run.sh` sai com 0 (inclusive nada a fazer ou série inválida) ou 1 (erro no catálogo ou algum par falhou; os outros pares são processados assim mesmo).

## Alarme

```bash
bash ofl_check.sh
```

Sai com 0 OK, 2 CRITICAL (heartbeat com mais de `OFL_CHECK_MAX_AGE_MIN`, padrão 30 min) ou 3 UNKNOWN (heartbeat ausente). Uma falha passageira de um par mantém o heartbeat anterior, então só alarma se as falhas persistirem.

## Uso manual

```bash
export PYTHONPATH=apps:$CLS_PYLIB

# o que o cron faz para um par: as 4 últimas entradas observadas
python3 apps/oflMain.py -r CGU -a 250 --operacional \
    --catalog catalog.db --cappi-dir cappi/ -s ./teste

# reprocessar um caso passado e verificar contra o volume observado
python3 apps/oflMain.py -r CGU -a 250 --target EPOCH --verify -s ./teste

# GIFs de uma execução
python3 apps/oflMakGIF.py -i ./teste -s ./out -f nowcast.gif

# quais pares estão prontos
python3 apps/oflListSeq.py [-r CGU] [-a 250] [--max-age 7200]
```

`oflMain.py` sai com 0 OK, 2 sem série válida, 1 erro (sem CAPPI, sem posição do radar, nenhum backend).

## Verificação

```bash
python3 apps/oflResVerif.py data/output/CGU_250_verify.jsonl [--lead 1] [--json resumo.json]
```

Uma tabela por par, lead e limiares: CSI/POD/FAR da soma das tabelas de contingência, intervalo de confiança de 95% por bootstrap, `dCSI` = backend − persistência (bootstrap pareado), MAE/bias e FSS. Casos duplicados contam uma vez.

## Testes

```bash
~/.venv/bin/python3 -m pytest
bash -n ofl_run.sh ofl_check.sh ofl_common.sh ofl_cfg.sh
shellcheck -x -S warning ofl_run.sh ofl_check.sh
```

Alterações em `cls_common.nowcast` pedem também as suítes do `cls.common` e do 25.u-net.

Para rodar de ponta a ponta sem tocar na produção (o catálogo é sempre aberto só para leitura):

```bash
OFL_PATH=/tmp/oflw OFL_CATALOG_DB=<catalog.db> OFL_CAPPI_DIR=<cappi> OFL_AGE_MAX_SECS=0 bash ofl_run.sh
```

O ambiente de teste com dados reais é o do `cls.test` (`tst_setup.sh`, `tst_cycle.sh`; `cls.test/test_env.md`).
