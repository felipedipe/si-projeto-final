# Projeto Final — Sistemas Inteligentes

Trabalho final da disciplina de **Sistemas Inteligentes** da UTFPR (campus Curitiba), ministrada pelo
**Prof. Cesar Augusto Tacla**.

**Equipe:** Felipe Dias Peixoto, Murilo Patricio Nascimento e Vinicius Nemetz Grabovski.

## Sobre o projeto

Um sistema multiagente que localiza e socorre vítimas em uma área de desastre, rodando no simulador
**VictimSim3**, desenvolvido pelo professor ([tacla/VictSim3](https://github.com/tacla/VictSim3)).

Partimos do esqueleto disponibilizado por ele e juntamos as soluções que cada integrante fez nas
tarefas 1 a 4 da disciplina:

1. **Exploração:** 5 exploradores percorrem o ambiente com uma busca em profundidade online (DFS),
   registram o mapa e leem os sinais vitais das vítimas, sempre voltando à base antes do tempo acabar.
2. **Classificação e regressão (tarefas 1 e 2):** redes neurais estimam a gravidade (tri) e a
   probabilidade de sobrevivência (sobr) de cada vítima encontrada.
3. **Agrupamento (tarefa 3):** K-Means divide as vítimas em grupos, que são distribuídos entre os
   socorristas (crianças só pelos socorristas 1 e 2).
4. **Sequenciamento (tarefa 4):** um algoritmo genético com 2-opt define a ordem de socorro de cada
   grupo, priorizando as vítimas mais graves.
5. **Socorro:** 5 socorristas seguem as suas rotas usando A* e voltam à base antes do tempo limite.

O enunciado completo está em [`docs/Tar5_enunciado_proj_final.pdf`](docs/Tar5_enunciado_proj_final.pdf).

## Como rodar

Com o [Miniconda](https://docs.conda.io/en/latest/miniconda.html) instalado, na raiz do repositório:

```bash
conda env create -f environment.yml
conda activate si-final

python main.py --cfg cfg/relaxada    # configuração relaxada
python main.py --cfg cfg/restrita    # configuração restrita
```

Opções: `--env` (pasta em `datasets/env/`) e `--vict` (pasta em `datasets/vict/`).
O padrão é o ambiente `75x75_410v` com as vítimas `410v`.

Os arquivos de cada execução (`cluster_*.txt`, `planejamento.csv` e a Tabela 1) são gravados em `saida/`.

## Resultados (ambiente 75x75, 410 vítimas)

| Configuração | Encontradas | Salvas |
|---|---|---|
| Relaxada | 329 (80,24%) | 329 (80,24%) |
| Restrita | 44 (10,73%) | 42 (10,24%) |

Os arquivos finais de cada configuração estão em `resultados/`.