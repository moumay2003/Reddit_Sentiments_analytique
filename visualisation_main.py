import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Configuration du style
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 10

# Charger les données
df = pd.read_csv('nvda_merged_with_predictions.csv')

# Créer une colonne index pour l'axe X
df['day'] = range(len(df))

# Séparer les données train et test
df_train = df[df['Close_predicted'].isna()]
df_test = df[df['Close_predicted'].notna()]

print("📊 Statistiques descriptives:")
print(df[['Close', 'Volume', 'RSI', 'avg_sentiment', 'avg_weighted_sentiment']].describe())
print(f"\n📈 Données d'entraînement: {len(df_train)} observations")
print(f"🎯 Données de test: {len(df_test)} observations")

# Créer une figure avec plusieurs subplots
fig = plt.figure(figsize=(18, 12))

# 1. Prix de clôture
ax1 = plt.subplot(3, 3, 1)
plt.plot(df['day'], df['Close'], color='#1f77b4', linewidth=2, label='Prix de Clôture')
plt.title('📈 Évolution du Prix de Clôture NVDA', fontsize=14, fontweight='bold')
plt.xlabel('Minutes')
plt.ylabel('Prix ($)')
plt.legend()
plt.grid(True, alpha=0.3)

# 2. Volume
ax2 = plt.subplot(3, 3, 2)
plt.bar(df['day'], df['Volume'], color='#9467bd', alpha=0.7)
plt.title('📊 Volume d\'Échange', fontsize=14, fontweight='bold')
plt.xlabel('Minutes')
plt.ylabel('Volume')
plt.grid(True, alpha=0.3)

# 3. RSI avec zones
ax3 = plt.subplot(3, 3, 3)
plt.plot(df['day'], df['RSI'], color='#2ca02c', linewidth=2, label='RSI')
plt.axhline(y=70, color='red', linestyle='--', alpha=0.7, label='Suracheté (70)')
plt.axhline(y=30, color='red', linestyle='--', alpha=0.7, label='Survendu (30)')
plt.fill_between(df['day'], 70, 100, alpha=0.1, color='red')
plt.fill_between(df['day'], 0, 30, alpha=0.1, color='red')
plt.title('📉 RSI (Relative Strength Index)', fontsize=14, fontweight='bold')
plt.xlabel('Minutes')
plt.ylabel('RSI')
plt.legend()
plt.grid(True, alpha=0.3)

# 4. Sentiment
ax4 = plt.subplot(3, 3, 4)
plt.plot(df['day'], df['avg_sentiment'], color='#ff7f0e', linewidth=2, label='Sentiment Moyen')
plt.plot(df['day'], df['avg_weighted_sentiment'], color='#e377c2', linewidth=2, label='Sentiment Pondéré')
plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
plt.title('💭 Analyse de Sentiment', fontsize=14, fontweight='bold')
plt.xlabel('Minutes')
plt.ylabel('Sentiment')
plt.legend()
plt.grid(True, alpha=0.3)

# 5. Prédictions vs Réalité
ax5 = plt.subplot(3, 3, 5)
plt.plot(df_train['day'], df_train['Close'], color='#1f77b4', linewidth=2, label='Prix Réel (Train)', alpha=0.7)
plt.plot(df_test['day'], df_test['Close_predicted'], color='#2ca02c', linewidth=2, label='Prédiction', marker='o', markersize=4)
plt.plot(df_test['day'], df_test['Close_actual_test'], color='#d62728', linewidth=2, label='Prix Réel (Test)', marker='s', markersize=4)
plt.title('🎯 Prédictions vs Réalité', fontsize=14, fontweight='bold')
plt.xlabel('Minutes')
plt.ylabel('Prix ($)')
plt.legend()
plt.grid(True, alpha=0.3)

# 6. Distribution du RSI
ax6 = plt.subplot(3, 3, 6)
sns.histplot(df['RSI'], bins=30, kde=True, color='#2ca02c', alpha=0.6)
plt.axvline(df['RSI'].mean(), color='red', linestyle='--', linewidth=2, label=f'Moyenne: {df["RSI"].mean():.2f}')
plt.title('📊 Distribution du RSI', fontsize=14, fontweight='bold')
plt.xlabel('RSI')
plt.ylabel('Fréquence')
plt.legend()

# 7. Corrélation Sentiment vs Prix
ax7 = plt.subplot(3, 3, 7)
scatter = plt.scatter(df['avg_sentiment'], df['Close'], c=df['RSI'], cmap='viridis', alpha=0.6, s=50)
plt.colorbar(scatter, label='RSI')
z = np.polyfit(df['avg_sentiment'], df['Close'], 1)
p = np.poly1d(z)
plt.plot(df['avg_sentiment'], p(df['avg_sentiment']), "r--", alpha=0.8, linewidth=2)
correlation = df['avg_sentiment'].corr(df['Close'])
plt.title(f'💡 Sentiment vs Prix (r={correlation:.3f})', fontsize=14, fontweight='bold')
plt.xlabel('Sentiment Moyen')
plt.ylabel('Prix ($)')
plt.grid(True, alpha=0.3)

# 8. Corrélation Volume vs Prix
ax8 = plt.subplot(3, 3, 8)
scatter = plt.scatter(df['Volume'], df['Close'], c=df['day'], cmap='plasma', alpha=0.6, s=50)
plt.colorbar(scatter, label='Jour')
correlation_vol = df['Volume'].corr(df['Close'])
plt.title(f'📊 Volume vs Prix (r={correlation_vol:.3f})', fontsize=14, fontweight='bold')
plt.xlabel('Volume')
plt.ylabel('Prix ($)')
plt.grid(True, alpha=0.3)

# 9. Erreur de prédiction
if len(df_test) > 0:
    ax9 = plt.subplot(3, 3, 9)
    errors = df_test['Close_actual_test'] - df_test['Close_predicted']
    mae = np.abs(errors).mean()
    rmse = np.sqrt((errors ** 2).mean())

    plt.plot(df_test['day'], errors, color='#d62728', linewidth=2, marker='o', markersize=5)
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    plt.fill_between(df_test['day'], errors, 0, where=(errors > 0), alpha=0.3, color='red', label='Sur-prédiction')
    plt.fill_between(df_test['day'], errors, 0, where=(errors <= 0), alpha=0.3, color='green', label='Sous-prédiction')
    plt.title(f'❌ Erreur de Prédiction\nMAE: ${mae:.2f} | RMSE: ${rmse:.2f}', fontsize=14, fontweight='bold')
    plt.xlabel('Minutes ')
    plt.ylabel('Erreur ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('nvda_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Matrice de corrélation
print("\n🔗 Matrice de corrélation:")
corr_matrix = df[['Close', 'Volume', 'RSI', 'avg_sentiment', 'avg_weighted_sentiment']].corr()
print(corr_matrix)

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('🔥 Matrice de Corrélation', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# Analyse des performances de prédiction
if len(df_test) > 0:
    print("\n🎯 Performance du Modèle:")
    print(f"MAE (Mean Absolute Error): ${mae:.4f}")
    print(f"RMSE (Root Mean Square Error): ${rmse:.4f}")
    print(f"MAPE (Mean Absolute Percentage Error): {(np.abs(errors) / df_test['Close_actual_test'] * 100).mean():.2f}%")

    # Scatter plot prédictions vs réalité
    plt.figure(figsize=(10, 8))
    plt.scatter(df_test['Close_actual_test'], df_test['Close_predicted'],
                alpha=0.6, s=100, c=df_test['day'], cmap='viridis')
    plt.plot([df_test['Close_actual_test'].min(), df_test['Close_actual_test'].max()],
             [df_test['Close_actual_test'].min(), df_test['Close_actual_test'].max()],
             'r--', lw=2, label='Ligne parfaite')
    plt.colorbar(label='Jour')
    plt.xlabel('Prix Réel ($)', fontsize=12)
    plt.ylabel('Prix Prédit ($)', fontsize=12)
    plt.title('🎯 Prédictions vs Valeurs Réelles', fontsize=16, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('prediction_scatter.png', dpi=300, bbox_inches='tight')
    plt.show()

# Statistiques par période
print("\n📅 Statistiques par période:")
print("\nPériode d'entraînement:")
print(df_train[['Close', 'Volume', 'RSI', 'avg_sentiment']].describe())
print("\nPériode de test:")
print(df_test[['Close', 'Volume', 'RSI', 'avg_sentiment']].describe())

print("\n✅ Analyse terminée! Les graphiques ont été sauvegardés.")
