# Roadmap — Projeto Final SI (entrega: qui 10/12, 13:00)

Três frentes em paralelo (**A, B e C**), cada uma na sua branch e mexendo nos **seus próprios arquivos**.
O que permite trabalhar separado são os **contratos** (seção 2): enquanto eles forem respeitados,
ninguém precisa esperar o outro terminar.

| Frente | Quem | Branch | Arquivos que SÓ essa pessoa edita |
|---|---|---|---|
| 0 — Setup | Felipe | `main` | tudo (só nesta etapa) |
| A — Exploração + resultados | ______ | `exploracao` | `exp.py`, `main.py`, `cfg/`, `painel.ipynb` |
| B — Pipeline do SOC_1 (T1–T4) | ______ | `pipeline` | `pipeline/` (menos `astar.py`), `modelos/`, `datasets/treino/` |
| C — A\* + execução do socorro | ______ | `socorro` | `soc.py`, `pipeline/astar.py` |

> Ninguém edita `vs/`. Se precisar mudar um arquivo de outra frente, peça no Discord para o dono fazer.

---

## 1. Cronograma de hoje (qua 09/12)

| Horário | O quê |
|---|---|
| 19:30 – 20:15 | **Etapa 0** (Felipe). Os outros: clonar, `conda env create`, rodar o `painel.ipynb`, ler a sua seção abaixo |
| 20:00 – 20:10 | **Decisão rápida no Discord:** quais T1/T2/T3/atribuição/T4 vamos usar (e de quem são) |
| 20:15 – 22:30 | **Etapa 1** — cada um na sua frente, testando **sozinho** com o mapa-oráculo |
| 22:30 – 23:30 | **Etapa 2** — integração na `main`, na ordem A → B → C |
| 23:30 – 00:30 | **Etapa 3** — rodar relaxada e restrita, simular teste cego, gerar os `cluster_*.txt` e as tabelas |
| amanhã até 12:00 | **Relatório** (cada um escreve a sua parte) |
| amanhã até 12:30 | **Upload no Moodle** + planilha |

---

## 2. Contratos entre as frentes (combinados na Etapa 0)

**Contrato 1 — Exploradores → SOC_1** (já existe no código do professor; a Frente A garante que vem cheio):

```python
self.resc.merge_maps(self.NAME, self.map, self.victims)
# self.map.map_data[(x, y)] = (dificuldade, victim_seq ou VS.NO_VICTIM, actions_res[8])
# self.victims = {seq: ((x, y), [vid, idade, fc, fr, pas, spo2, temp, pr, sg, fx, queim, gcs, avpu])}
# (x, y) relativos à base = (0, 0); seq começa em 0, vid começa em 1; idade = vs[1]
```

**Contrato 2 — Pipeline (B) → Socorristas (C):**

```python
# pipeline/planejador.py
def planejar(mapa, vitimas, n_soc=5, pasta_saida="saida"):
    """Recebe o mapa mesclado e as vítimas do SOC_1.
    Retorna (rotas, info):
      rotas = {1: [seq, seq, ...], 2: [...], ..., 5: [...]}   # ORDENADAS; chave i = SOC_i
      info  = {seq: {"tri": int, "sobr": float, "idade": int}} # previstos por T1/T2
    Regra obrigatória: vítima com idade <= 12 só pode estar nas rotas 1 ou 2.
    Efeito colateral: grava pasta_saida/cluster_1.txt ... cluster_5.txt (formato da T4)."""
```

**Contrato 3 — A\* (C), que também pode ser usado pela Frente A na volta à base:**

```python
# pipeline/astar.py
def astar(mapa, inicio, fim, custo_linha=1.0, custo_diag=1.5, dif_min=0.5):
    """Caminho mais barato SÓ por células conhecidas do mapa.
    Retorna (passos, custo): passos = [(dx, dy), ...]; (None, inf) se não houver caminho."""
```

Custo de um passo no simulador (`vs/physical_agent.py`): `COST_LINE` ou `COST_DIAG` × **dificuldade da célula de destino**.

---

## 3. Etapa 0 — Setup (Felipe, antes de todo mundo criar branch)

- [ ] `main.py`: `range(5)` e receber parâmetros
      `python main.py --env 75x75_410v --vict 410v --cfg cfg/relaxada`
      (padrão = 75x75_410v / 410v / cfg/relaxada)
- [ ] `soc.py`: `explorers_remaining = {"EXP_1", ..., "EXP_5"}` e `range(5)` no envio aos socorristas
- [ ] `cfg/relaxada/` (EXP TLIM **4000**, SOC TLIM **2000**) e `cfg/restrita/` (EXP **400**, SOC **200**),
      cada uma com `exp_1..5.txt` e `soc_1..5.txt` (copiar o formato do `cfg/exp_1.txt`; cores diferentes por agente)
- [ ] **Stubs** com as assinaturas dos contratos: `pipeline/__init__.py`, `pipeline/planejador.py`
      (retorna rotas vazias) e `pipeline/astar.py` (retorna `(None, inf)`)
- [ ] **Mapa-oráculo** `ferramentas/mapa_oraculo.py`: monta um `Map` + `victims` **completos** a partir de
      `env_obst.txt`, `env_victims.txt`, `env_config.txt` (BASE) e `data.csv`, no MESMO formato do Contrato 1.
      Serve para B e C testarem sem depender dos exploradores.
- [ ] Rodar `python main.py` (tem que abrir com 10 agentes, sem erro), commit e push na `main`
- [ ] Avisar no Discord: "pode criar branch"

---

## 4. Frente A — Exploração + resultados (`exploracao`)

Objetivo: os 5 exploradores cobrem o máximo do mapa, com pouca sobreposição, e **voltam vivos**.

- [ ] **A1. Online DFS** em `exp.py` (substitui o `get_next_position` aleatório): para cada célula, guardar as
      direções ainda não tentadas; avançar na primeira livre; quando não houver mais nenhuma, fazer backtrack pela pilha.
- [ ] **A2. Coordenação:** cada explorador com uma **ordem de direções diferente** (ex.: EXP_i começa pela direção
      `2*(i-1) % 8`, ou cada um "puxa" para um quadrante). Medir e comparar.
- [ ] **A3. Ler sinais vitais** de toda vítima encontrada (`read_vital_signals`) e gravar em `self.victims`
      e no `map` (Contrato 1).
- [ ] **A4. Volta segura:** voltar quando `rtime <= custo de volta + margem`. Versão 1: custo do caminho da pilha.
      Versão 2 (depois do merge da C): `astar(...)` até `(0, 0)` no próprio mapa. **Essencial na restrita (400).**
- [ ] **A5. `painel.ipynb`:** rodar as duas configs, salvar logs e **extrair do log** (o simulador já imprime):
      vítimas encontradas por explorador e no total → **sobreposição** `(Ve1+...+Ve5)/Ve − 1`;
      encontradas e salvas por estado (VD/AM/VM/PR) → **tabela acumulada**.
- **Teste sozinho:** `python main.py --cfg cfg/relaxada` → ver % de vítimas encontradas e se todos os EXP voltam.
- **Pronto quando:** relaxada encontra a grande maioria das 410 vítimas, todos voltam vivos nas duas configs,
  e o painel mostra a sobreposição.

---

## 5. Frente B — Pipeline do SOC_1 (`pipeline`)

Objetivo: implementar `planejar()` (Contrato 2) reaproveitando o que já fizemos nas tarefas 1–4.

- [X] **B1. Modelos:** copiar o script de treino escolhido (T1 classificador e T2 regressor), mais os dados de treino
      para `datasets/treino/`; **retreinar dentro do `si-final`** (scikit-learn 1.7.2) e salvar em `modelos/`.
- [X] **B2. `pipeline/classificacao.py`:** `prever(vitimas) -> DataFrame` com seq, x, y, idade, tri, sobr
      (features = idade, fc, fr, pas, spo2, temp, pr, sg, fx, queim; vs[1:11]).
- [X] **B3. `pipeline/clustering.py`:** a T3 escolhida, transformada em função (nada de ler `map.csv` fixo;
      nada de número de cluster fixo no código → **precisa funcionar no teste cego**).
- [X] **B4. `pipeline/atribuicao.py`:** clusters → SOC 1..5, com **idade ≤ 12 só nos SOC 1 e 2**
      (incluir um `assert` que verifica isso).
- [X] **B5. `pipeline/sequenciamento.py`:** a T4 escolhida (AG ou têmpera), uma rota por socorrista.
      Distância euclidiana é suficiente aqui; o custo real quem calcula é o A\* da Frente C.
- [X] **B6. `planejar()`** juntando B2–B5 e gravando `saida/cluster_1..5.txt`.
- **Teste sozinho:** `python -m pipeline.planejador` usando o **mapa-oráculo** → 5 rotas, todas as vítimas
  atribuídas uma única vez, `assert` das crianças OK, tempo de execução de poucos segundos.
- **Pronto quando:** roda com o oráculo do 75x75 **e** de outro ambiente (ex.: `94x94_408v`), sem mudar nada no código.

---

## 6. Frente C — A\* + execução do socorro (`socorro`)

Objetivo: cada socorrista recebe a sua rota, vai de vítima em vítima pelo A\* e **volta à base antes do TLim**.

- [ ] **C1. `pipeline/astar.py`** (Contrato 3): vizinhos = 8 direções, só células que estão no mapa e não são parede
      (usar `actions_res == VS.CLEAR`); `g(n)` = custo acumulado; `h(n)` = **distância octile × `dif_min`**
      (admissível e consistente; dificuldade mínima no 75x75 = 0,5 → passar a menor dificuldade vista no mapa).
- [ ] **C2. `soc.py` → `merge_maps`:** depois de juntar os 5 mapas, chamar `planejar(self.map, self.victims)`
      e enviar a cada `SOC_i` a sua rota + `info`.
- [ ] **C3. `soc.py` → `do_rescue`:** montar `self.plan` simulando a rota: para cada próxima vítima,
      `custo(atual→vítima) + COST_FIRST_AID + custo(vítima→base) + margem <= tempo restante`?
      Se sim, adiciona os passos (o último passo marca `there_is_vict=True`); se não, **encerra e planeja a volta à base**.
- [ ] **C4. Registro para a Tabela 1:** cada socorrista grava em `saida/tabela1_<SOC>.csv`:
      agente, nº de vítimas planejadas por tri, custo total do A\*, média e desvio padrão do `sobr`.
- **Teste sozinho:** com o **mapa-oráculo** e uma rota "fake" (ex.: as 10 vítimas mais próximas da base,
  até o `planejar()` da B ficar pronto) → o socorrista salva as vítimas e termina **na base com tempo ≥ 0**,
  na relaxada (2000) e na restrita (200).
- **Pronto quando:** nenhum socorrista morre nas duas configs, e o A\* testado à mão em 2–3 pares de pontos
  bate com o custo cobrado pelo simulador.

---

## 7. Etapa 2 — Integração (22:30)

Ordem para evitar conflito: **A → B → C** (cada um abre um Pull Request; outra pessoa revisa rápido e faz o merge).

1. Merge `exploracao` → rodar → os exploradores entregam os mapas.
2. Merge `pipeline` → rodar → aparecem `saida/cluster_*.txt`.
3. Merge `socorro` → rodar → vítimas salvas e todos na base.
4. Frente A troca a volta da pilha pelo `astar` (A4, versão 2), se der tempo.

Se quebrar: quem fez o último merge conserta; os outros seguem na Etapa 3.

---

## 8. Etapa 3 — Testes e resultados

- [ ] Rodar **relaxada** e **restrita** no `75x75_410v` (pelo painel; os logs ficam em `saida/logs/`)
- [ ] **Teste cego simulado:** rodar com `--env 94x94_408v --vict 408v` sem mudar código
- [ ] Guardar os `cluster_*.txt` finais (eles vão no upload)
- [ ] Gerar no painel: Tabela 1 (relaxada e restrita), tabela acumulada e sobreposição
- [ ] Preencher a planilha "RESULTADOS TESTES RELATÓRIO"

---

## 9. Relatório (amanhã de manhã)

| Seção do enunciado | Quem escreve |
|---|---|
| 1. Síntese: exploração | A |
| 1. Síntese: classificação, regressão, clustering, atribuição, sequenciamento (técnica + **quem propôs**) | B |
| 1. Síntese: execução do socorro, interrupção e retorno | C |
| 2. A\*: g(n), h(n), admissibilidade/consistência + Tabela 1 | C |
| 3. Resultados acumulados + sobreposição + "a diferença foi linear?" | A |
| Revisão final, PDF, upload no Moodle (código **sem `vs/`**, `cluster_*.txt`, PDF) | todos / B |

Questões 4 e 5 são opcionais e **sem LLM** (regra do professor).

---

## 10. Combinados de git

```bash
git checkout main && git pull           # sempre antes de criar ou atualizar a branch
git checkout -b <sua-branch>
git add <seus arquivos> && git commit -m "A1: online DFS básico"   # commits pequenos, com o ID do item
git push -u origin <sua-branch>
git merge main                          # trazer o que já entrou na main para a sua branch
```

- Mensagem de commit começando pelo ID do item (`A2:`, `B4:`, `C3:`), para todo mundo saber o que andou.
- Ao terminar um item, marcar o checkbox neste arquivo **na sua branch** (cada um só marca os seus).
- No Discord, avisar só: **"terminei X"**, **"travei em Y"** ou **"vou mexer em arquivo de outra frente"**.