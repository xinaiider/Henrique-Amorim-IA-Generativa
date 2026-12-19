# ==============================================================
# Análise de Churn - Matriz de Confusão e Avaliação do Modelo
# ==============================================================

# Importação das bibliotecas necessárias
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# --------------------------------------------------------------
# 1. Geração de dados sintéticos realistas de churn
# --------------------------------------------------------------
# Criamos um dataset artificial com características típicas de
# clientes de uma empresa de serviços (telecom, streaming, etc.)
np.random.seed(42)
n_samples = 2500

# Features (variáveis explicativas)
tempo_contrato = np.random.randint(1, 48, n_samples)          # meses de contrato
valor_mensal = np.round(np.random.uniform(40, 280, n_samples), 2)  # valor da mensalidade
reclamacoes = np.random.poisson(1.8, n_samples)               # número de reclamações
nota_satisfacao = np.random.randint(1, 6, n_samples)          # nota de 1 a 5
chamados_suporte = np.random.poisson(2.2, n_samples)          # chamados abertos

# Criação da probabilidade realista de cancelamento (logit)
# Quanto maior o tempo de contrato, valor, reclamações e chamados → maior chance de cancelar
# Quanto maior a nota de satisfação → menor chance de cancelar
logit = (
    -3.2
    + 0.045 * tempo_contrato
    + 0.010 * valor_mensal
    + 0.70 * reclamacoes
    - 0.90 * nota_satisfacao
    + 0.50 * chamados_suporte
)

# Transforma o logit em probabilidade (função sigmoide)
prob_cancel = 1 / (1 + np.exp(-logit))

# Gera a variável alvo (0 = não cancelou, 1 = cancelou)
cancelou = (np.random.rand(n_samples) < prob_cancel).astype(int)

# Monta o DataFrame final
df = pd.DataFrame({
    "tempo_contrato": tempo_contrato,
    "valor_mensal": valor_mensal,
    "reclamacoes": reclamacoes,
    "nota_satisfacao": nota_satisfacao,
    "chamados_suporte": chamados_suporte,
    "cancelou": cancelou
})

print("=" * 55)
print("DADOS CARREGADOS COM SUCESSO")
print("=" * 55)
print(f"Total de linhas: {len(df)}")
print("\nDistribuição da variável alvo (cancelou):")
print(df["cancelou"].value_counts(normalize=True).round(3))
print()

# --------------------------------------------------------------
# 2. Separação das variáveis (X) e do alvo (y)
# --------------------------------------------------------------
# X = todas as colunas menos a coluna "cancelou"
# y = apenas a coluna "cancelou" (o que queremos prever)
X = df.drop("cancelou", axis=1)
y = df["cancelou"]

# --------------------------------------------------------------
# 3. Divisão em treino e teste
# --------------------------------------------------------------
# train_test_split: separa os dados em treino (80%) e teste (20%)
# stratify=y → mantém a mesma proporção de cancelamentos nos dois conjuntos
# random_state=42 → garante que o resultado seja sempre o mesmo
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------------------------------------
# 4. Treinamento do modelo Random Forest
# --------------------------------------------------------------
# RandomForestClassifier: algoritmo de ensemble que cria várias
# árvores de decisão e combina as previsões delas.
# n_estimators=150 → usa 150 árvores
# random_state=42 → reprodutibilidade
model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# --------------------------------------------------------------
# 5. Previsões
# --------------------------------------------------------------
# predict() → retorna a classe prevista (0 ou 1) usando threshold 0.50
y_pred = model.predict(X_test)

# predict_proba() → retorna a probabilidade de cada classe
# [:, 1] pega apenas a probabilidade da classe positiva (cancelou = 1)
y_proba = model.predict_proba(X_test)[:, 1]

# --------------------------------------------------------------
# 6. Classification Report (inclui Precision, Recall e F1)
# --------------------------------------------------------------
# classification_report: mostra métricas detalhadas por classe
# Recall da classe 1 é especialmente importante em problemas de churn
print("=" * 55)
print("CLASSIFICATION REPORT (Threshold padrão = 0.50)")
print("=" * 55)
print(classification_report(y_test, y_pred, digits=4))

# roc_auc_score: mede a capacidade do modelo de distinguir as classes
# Usa as probabilidades (y_proba) e não as classes preditas
print(f"ROC AUC Score: {roc_auc_score(y_test, y_proba):.4f}")
print()

# --------------------------------------------------------------
# 7. Matriz de Confusão
# --------------------------------------------------------------
# confusion_matrix: gera a matriz com os acertos e erros do modelo
# Formato:
# [[Verdadeiros Negativos, Falsos Positivos],
#  [Falsos Negativos,     Verdadeiros Positivos]]
cm = confusion_matrix(y_test, y_pred)

print("=" * 55)
print("MATRIZ DE CONFUSÃO")
print("=" * 55)
print(cm)
print()

# Contagem dos Falsos Negativos (clientes que cancelaram e o modelo não pegou)
falsos_negativos = cm[1, 0]
print(f"Falsos Negativos (cliente cancelou e modelo não detectou): {falsos_negativos}")
print()

# --------------------------------------------------------------
# 8. Gráfico de Calor (Heatmap) da Matriz de Confusão
# --------------------------------------------------------------
plt.figure(figsize=(8, 6))

# sns.heatmap: cria o gráfico de calor
# annot=True → mostra os números dentro das células
# fmt="d" → formata os números como inteiros
# cmap="Blues" → paleta de cores azul
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Não Cancelou (0)", "Cancelou (1)"],
    yticklabels=["Não Cancelou (0)", "Cancelou (1)"],
    cbar=True
)

plt.title("Matriz de Confusão - Auditoria do Modelo de Churn", fontsize=14, pad=15)
plt.xlabel("Previsto pelo Modelo", fontsize=12)
plt.ylabel("Valor Real", fontsize=12)
plt.tight_layout()

# Salva a imagem no mesmo diretório do script
plt.savefig("matriz_auditoria.png", dpi=150, bbox_inches="tight")
print("Arquivo salvo com sucesso: matriz_auditoria.png")
plt.show()

# --------------------------------------------------------------
# 9. Conclusão rápida (exibida no terminal)
# --------------------------------------------------------------
print("\n" + "=" * 55)
print("CONCLUSÃO")
print("=" * 55)
print("""
O modelo apresenta um desempenho razoável, porém ainda deixa passar
uma quantidade relevante de clientes que realmente cancelam
(Falsos Negativos).

Recomendação: 
→ Realizar ajustes no modelo (principalmente baixar o threshold 
  de decisão e/ou balancear as classes) antes de colocar em produção.
→ Não é necessário treinar do zero, mas sim refinar o modelo atual.
""")
