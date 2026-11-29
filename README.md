# SmartOccupancy AI — Predição de Ocupação Predial com IoT e Machine Learning

Projeto de encerramento desenvolvido para o curso **SCTEC Aperfeiçoar - Integração de IA com Dados [T1]** (SENAI/SC), focado na construção de um pipeline completo de Ciência de Dados aplicado à **Automação Predial e Eficiência Energética na Indústria 4.0**.

---

## Sumário

1. [Contexto e Problema de Negócio](#-contexto-e-problema-de-negócio)
2. [Arquitetura do Pipeline](#-arquitetura-do-pipeline)
3. [Dicionário de Dados](#-dicionário-de-dados)
4. [Etapas do Desenvolvimento (Fases 1 a 7)](#-etapas-do-desenvolvimento-fases-1-a-7)
5. [Estrutura do Repositório e Fluxo Git](#-estrutura-do-repositório-e-fluxo-git)
6. [Como Executar o Projeto](#-como-executar-o-projeto)
7. [Resultados e Veredito Técnico](#-resultados-e-veredito-técnico)
8. [Melhorias Futuras](#-melhorias-futuras)
9. [Apresentação em Vídeo](#-apresentação-em-vídeo)
10. [Autora](#-autora)

---

## Contexto e Problema de Negócio

Em complexos industriais e escritórios operacionais equipados com sensores ambientais IoT, sistemas de climatização (HVAC) e iluminação permanecem frequentemente ativos em salas desocupadas, gerando alto desperdício energético e custos operacionais desnecessários.

O **SmartOccupancy AI** atua como uma solução preditiva binária que analisa leituras ambientais em tempo real para classificar se um ambiente está **ocupado (`1`)** ou **desocupado (`0`)**, viabilizando o desligamento automatizado e inteligente de equipamentos sem comprometer o conforto térmico e luminoso dos colaboradores.

---

## Arquitetura do Pipeline

```text
[Base IoT (.csv)] 
       │
       ▼
[Fase 1: EDA] ──► Análise estatística (.describe), distribuições e correlação de Pearson
       │
       ▼
[Fase 2: Data Prep] ──► Remoção de duplicadas, análise de nulos (mediana) e outliers (boxplots)
       │
       ▼
[Fase 3: Feature Engineering] ──► Criação da variável ambiental `razao_co2_luz`
       │
       ▼
[Fase 4: Split Estratificado] ──► 80% Treino / 20% Teste (`stratify=y`, `random_state=42`)
       │
       ├──► [Fase 5: StandardScaler] ──► `fit_transform` (Treino) / `transform` (Teste) ──► [KNN]
       │
       └──► [Dados Originais sem Escala] ─────────────────────────────────────────────► [Árvore de Decisão]
                                                                                                │
                                                                                                ▼
                                                                           [Fases 6 e 7: Ajuste de Hiperparâmetros & Veredito]
```

---


## Etapas do Desenvolvimento (Fases 1 a 7)

* **Fase 1 — Análise Exploratória (EDA):** Inspeção de dimensões, tipos de dados, resumo estatístico e plotagem de histogramas, gráfico de proporção de classes (`Occupancy`) e matriz de correlação de Pearson, identificando forte correlação positiva entre luminosidade, CO₂ e ocupação, além de assimetria nas distribuições.
* **Fase 2 — Limpeza e Tratamento (Data Prep):** Verificação e remoção de registros duplicados, checagem de valores ausentes (justificando o uso da **mediana** devido à assimetria das distribuições) e análise de *outliers* via boxplots.
* **Fase 3 — Feature Engineering:** Criação da variável `razao_co2_luz` para diferenciar ambientes vazios com incidência de luz natural de salas efetivamente ocupadas.
* **Fase 4 — Divisão e Balanceamento:** Separação estratificada (`80%` treino / `20%` teste, `stratify=y`, `random_state=42`) realizada antes de qualquer transformação estatística para prevenir **Data Leakage**.
* **Fase 5 — Escalonamento (`StandardScaler`):** Padronização aplicada exclusivamente aos dados do **KNN** (`fit_transform` no treino e `transform` no teste), mantendo os dados originais para a **Árvore de Decisão** por sua invariância à escala.
* **Fase 6 — Ajuste de Hiperparâmetros e Controle de Overfitting:** Avaliação comparativa entre treino e teste para `K = [1, 3, 5, 7]` no KNN e `max_depth = [3, 5, None]` na Árvore de Decisão.
* **Fase 7 — Avaliação Final:** Seleção do modelo vencedor com base na acurácia generalizada no conjunto de teste.

---

## Estrutura do Repositório e Fluxo Git

```text
projeto-final-machine-learning/
├── data/                        # Base de dados IoT utilizada no pipeline (caminho relativo)
├── projeto_ocupacao.ipynb       # Jupyter Notebook completo dividido nas 7 fases
├── requirements.txt             # Lista de dependências e versões Python
└── README.md                    # Documentação técnica do projeto
```

##  Como Executar o Projeto

### Pré-requisitos
* Python 3.9+
* Git
* Scikit Learn
* MatplotLib
*Seaborn

### Passo a Passo
1. **Clone o repositório:**
   ```bash
   git clone https://github.com/lilianseverinodasilva-cpu/projeto-final-machine-learning.git
   cd projeto-final-machine-learning
   ```

2. **Crie e ative um ambiente virtual:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Linux/Mac:
   source venv/bin/activate
   ```

3. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Execute o Jupyter Notebook:**
   Abra o arquivo `.ipynb` no Jupyter Notebook ou VS Code e execute todas as células sequencialmente (`Run All`).

---

## Resultados e Veredito Técnico

### Comparativo de Hiperparâmetros (Fase 6)

| Algoritmo | Configuração | Acurácia Treino | Acurácia Teste | Diagnóstico |
| :--- | :---: | :---: | :---: | :--- |
| **KNN** | `K = 1` | 100,00% | 99,17% | *Overfitting* (memorização do treino) |
| **KNN** | `K = 3` | 99,64% | 99,27% | Boa generalização |
| **KNN** | **`K = 5`** | **99,53%** | **99,29%** | **Melhor desempenho e estabilidade** |
| **KNN** | `K = 7` | 99,45% | 99,20% | Leve perda de sensibilidade |
| **Árvore de Decisão** | **`max_depth = 3`** | **99,03%** | **98,83%** | **Melhor equilíbrio da árvore** |
| **Árvore de Decisão** | `max_depth = 5` | 99,17% | 98,78% | Início de sobreajuste |
| **Árvore de Decisão** | `max_depth = None` | 100,00% | 98,78% | *Overfitting* (sem poda) |

### Veredito Final (Fase 7)
* **Modelo Escolhido:** **KNN (`n_neighbors = 5`)**, com **99,29%** de acurácia no conjunto de teste (superando os **98,83%** da Árvore de Decisão com `max_depth = 3`).
* **Justificativa:** O KNN obteve a maior taxa de acerto em dados inéditos, reduzindo falsos acionamentos no sistema de HVAC e iluminação. Em cenários de hardware embarcado com restrição extrema de memória, a Árvore de Decisão (`max_depth = 3`) permanece como alternativa secundária viável pelo baixíssimo custo computacional em inferência.

---

## Melhorias Futuras

* Incorporar métricas sensíveis ao desbalanceamento de classes (**Precision, Recall, F1-Score e Matriz de Confusão**) para monitorar especificamente falsos negativos (desligar a iluminação com ocupantes na sala).
* Implementar validação cruzada estratificada (**Stratified K-Fold**) para avaliação estatística em múltiplas partições.
* Testar algoritmos de *ensemble* (**Random Forest** e **XGBoost**) e exportar o modelo treinado (`joblib`) para consumo via **API REST (FastAPI)**.

---

## Apresentação em Vídeo

* **Vídeo Demonstrativo (Google Drive / YouTube):** `[Insira aqui o link público em modo leitor]`

---

## Autora

Lilian Severino da Silva

**Lilian Severino da Silva**  
Projeto desenvolvido no programa **SCTEC Aperfeiçoar — Integração de IA com Dados** (SENAI/SC).
