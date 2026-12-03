# Projeto Final — Sistemas Inteligentes (UTFPR, Prof. Tacla)

Sistema multiagente de localização e socorro de vítimas no simulador **VictimSim3**.

- Enunciado: [`docs/Tar5_enunciado_proj_final.pdf`](docs/Tar5_enunciado_proj_final.pdf)
- Fluxograma e instalação: [`docs/Fluxograma_visao_geral_projeto.pdf`](docs/Fluxograma_visao_geral_projeto.pdf)
- Atributos das vítimas: [`docs/atributos_vitimas.md`](docs/atributos_vitimas.md)
- Entrega: **quinta, 10/12/2026, 13:00**

> **Estado atual: blank state.** Este repositório contém **apenas** o esqueleto que o professor
> mandou copiar (`sma/2026_1` do repositório [tacla/VictSim3](https://github.com/tacla/VictSim3)),
> sem nenhuma alteração. Tudo o que fizermos daqui para frente aparece no histórico do git.

---

## Estrutura

```
si-projeto-final/
├── main.py          # [professor] instancia ambiente e agentes (hoje: 3 EXP + 3 SOC, ambiente 94x94)
├── exp.py           # [professor] explorador ALEATÓRIO -> vamos trocar por online DFS
├── soc.py           # [professor] socorrista; SOC_1 é o mestre e junta os mapas -> falta todo o socorro
├── map.py           # [professor] estrutura do mapa explorado
├── cfg/             # [professor] configuração de cada agente (TLIM, custos, cores)
├── vs/              # [professor] o simulador VictimSim3 — NÃO EDITAR, NÃO VAI NO UPLOAD
├── datasets/
│   ├── env/75x75_410v/   # ambiente do PROJETO (base 30,40)
│   ├── env/94x94_408v/   # ambiente que o main.py original usa (só para testar o esqueleto)
│   ├── vict/410v/        # sinais vitais do PROJETO
│   └── vict/408v/        # sinais vitais do esqueleto original
├── docs/            # enunciado, fluxograma, atributos
├── painel.ipynb     # notebook para rodar e acompanhar as simulações
├── environment.yml  # ambiente conda (todos usam o mesmo)
└── saida/logs/      # logs gerados pelo painel (ignorado pelo git)
```

---

## Parte 1 — Instalar o conda (só se ainda não tiver)

Teste no terminal:

```bash
conda --version
```

Se aparecer algo como `conda 24.x.x`, pule para a **Parte 2**. Se der "comando não encontrado", instale o
**Miniconda** (é o Anaconda "enxuto": mesmo `conda`, sem os 3 GB de pacotes que não vamos usar).
Se você já tem o **Anaconda** completo, ele serve igualzinho.

### Linux (Ubuntu/Debian)

```bash
cd ~
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

- Leia/aceite a licença (Enter até o fim, depois `yes`).
- Aceite o local padrão (`~/miniconda3`).
- Quando perguntar *"initialize Miniconda3 by running conda init?"*, responda **`yes`**.
- **Feche e abra o terminal de novo.** O prompt deve começar com `(base)`.
- Teste: `conda --version`

(Opcional) para o `(base)` não ativar sozinho toda vez: `conda config --set auto_activate_base false`

### Windows

1. Baixe o instalador **Miniconda3 Windows 64-bit** em <https://www.anaconda.com/download/success>
   (role até "Miniconda Installers").
2. Execute com as opções padrão ("Just Me", pasta sugerida).
3. No menu Iniciar, abra **"Anaconda Prompt (miniconda3)"**. **Use sempre esse terminal** para os
   comandos `conda` deste README (o PowerShell/CMD comum não reconhece `conda` por padrão).
4. Teste: `conda --version`

Precisa também do **Git**: <https://git-scm.com/download/win> (opções padrão).

### macOS

Baixe o instalador `.pkg` do Miniconda (Apple Silicon M1/M2/M3 **ou** Intel, conforme seu Mac) em
<https://www.anaconda.com/download/success>, instale, abra um terminal novo e teste `conda --version`.

---

## Parte 2 — Clonar e criar o ambiente

```bash
git clone https://github.com/<usuario>/si-projeto-final.git
cd si-projeto-final

conda env create -f environment.yml    # demora alguns minutos na primeira vez
conda activate si-final
```

Conferir:

```bash
python -c "import pygame, sklearn, pandas; print('ok', sklearn.__version__)"
```

**Sempre** rode `conda activate si-final` antes de trabalhar no projeto (o prompt mostra `(si-final)`).

Quando alguém mudar o `environment.yml`, os outros atualizam com:

```bash
conda env update -f environment.yml --prune
```

---

## Parte 3 — Rodar

> Rodar **sempre a partir da raiz do repositório** (o `main.py` procura `cfg/` e `datasets/` na pasta atual).

### Pelo terminal

```bash
conda activate si-final
python main.py
```

Abre a janela do pygame com a simulação. No fim, o terminal imprime as estatísticas e mostra
`ENV: Tecle qualquer coisa para encerrar >>` — aperte **Enter**.

### Pelo notebook (painel)

```bash
conda activate si-final
jupyter lab
```

Abra `painel.ipynb`. Ele roda o `main.py` em um processo separado (assim a janela do pygame não trava o
kernel), salva o log em `saida/logs/` e mostra o resumo.

**VS Code:** abra a pasta, instale as extensões *Python* e *Jupyter*, e em
"Select Kernel / Python Interpreter" escolha **`si-final`**.

---

## Parte 4 — Como trabalhar em trio (git)

```bash
git pull                          # SEMPRE antes de começar
git checkout -b exploracao        # uma branch por frente de trabalho
# ... edita, testa ...
git add .
git commit -m "exp: online DFS básico"
git push -u origin exploracao     # depois abre Pull Request no GitHub para a main
```

Combinados:

- **Não editar nada em `vs/`** (é o simulador; não vai no upload).
- Caminhos sempre **relativos** à raiz (nada de `/home/fulano/...` ou `C:\Users\...`).
- **Só uma pessoa edita o `painel.ipynb`** por vez (notebook dá conflito de merge feio). Os outros só executam.
- Antes de dar push na `main`, rodar `python main.py` e ver se não quebrou.

---

## O que falta fazer (checklist)

**Base**
- [ ] Adaptar para **5 exploradores e 5 socorristas** (`main.py`, `soc.py` → `range(5)` e `explorers_remaining`; criar `cfg/exp_4,5` e `soc_4,5`)
- [ ] Criar as duas configurações: **relaxada** (EXP 4000 / SOC 2000) e **restrita** (EXP 400 / SOC 200)
- [ ] Apontar o `main.py` para `75x75_410v` / `410v` (e aceitar ambiente/config por parâmetro, para o teste cego)

**Decisões do trio** (vão para o relatório com o nome de quem propôs)
- [ ] T1 classificador, T2 regressor, T3 clustering, atribuição, T4 sequenciamento

**Implementação**
- [ ] Exploração com **online DFS** coordenado entre os 5 exploradores
- [ ] SOC_1: mapa mesclado → tri/sobr → clustering → atribuição (≤ 12 anos só SOC 1 e 2) → sequenciamento → `cluster_*.txt`
- [ ] **A\*** no mapa explorado (heurística admissível; dificuldade mínima no 75x75 = 0,5)
- [ ] Execução do socorro com `first_aid()` e retorno à base antes do TLim
- [ ] Registro dos resultados (sobreposição, Tabela 1, tabela acumulada)

**Entrega**
- [ ] Rodar relaxada e restrita; testar em outro ambiente (simular teste cego)
- [ ] Relatório PDF + planilha "RESULTADOS TESTES RELATÓRIO"
- [ ] Moodle: código (sem `vs/`), `cluster_*.txt` ordenados, PDF

---

## Problemas comuns

| Problema | Solução |
|---|---|
| `conda: command not found` (Linux/mac) | Fechar e abrir o terminal; se persistir: `~/miniconda3/bin/conda init` e reabrir |
| `conda` não reconhecido (Windows) | Usar o **Anaconda Prompt**, não o PowerShell/CMD |
| Pergunta sobre *Terms of Service* do canal da Anaconda | Aceitar (`conda tos accept`) ou responder `a`/`yes` quando pedir |
| `ModuleNotFoundError: pygame` | Esqueceu `conda activate si-final` |
| `FileNotFoundError` em `cfg/` ou `datasets/` | Rodar de dentro da pasta raiz do repositório |
| Janela do pygame não fecha / kernel travado | Usar o painel (roda em subprocesso) ou rodar pelo terminal |
| Aviso de versão ao carregar `.joblib` | Fixar a versão do scikit-learn no `environment.yml` (ver TODO) |

Sem conda de jeito nenhum? Alternativa com venv:
`python3 -m venv .venv && source .venv/bin/activate && pip install numpy pandas scikit-learn joblib matplotlib jupyterlab pygame`
(Windows: `.venv\Scripts\activate`).
