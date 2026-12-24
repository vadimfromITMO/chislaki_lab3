import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
np.random.seed(42)

import sklearn.datasets
import plotly.graph_objects as go
from plotly.subplots import make_subplots


group_A = np.random.randn(1000)

group_B = np.random.uniform(-3, np.nextafter(3, np.inf), 1000)

group_C1 = np.random.normal(-2, 0.5, 500)
group_C2 = np.random.normal(2, 0.5, 500)
group_C = np.concatenate((group_C1, group_C2))
np.random.shuffle(group_C)

samples = pd.DataFrame({"A": group_A, "B": group_B, "C": group_C})
samples.to_csv("samples.csv", index=False)


names = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
iris = sklearn.datasets.load_iris(as_frame=True)
df_iris = iris.frame.copy()
df_iris.columns = names
df_iris["species"] = df_iris["species"].map(pd.Series(iris.target_names))

print("="*30 + "ПРИМЕР 5 СТРОК" + "="*30)
print(df_iris.head(5))
print("="*30 + "РАЗМЕРЫ ДАТАСЕТА" + "="*30)
print(f"Количество строк: {df_iris.shape[0]}, Количество столбцов: {df_iris.shape[1]}")
print("="*30 + "ИНФОРМАЦИЯ С ПРОПУСКАМИ И ТИПАМИ ДАННЫХ" + "="*30)
print(df_iris.info())
print("="*30 + "КОЛИЧЕСТВО НАБЛЮДЕНИЙ КАЖДОГО ВИДА" + "="*30)
print(df_iris.groupby("species")["sepal_length"].count())

print("Пропуски по столбцам:")
print(df_iris.isna().sum())


def Clean(mass):
    return [i for i in mass if i is not None and not np.isnan(i)]

def Count(mass):
    count = 0
    for i in Clean(mass):
        count += 1
    return count

def Mean(mass):
    mass = Clean(mass)
    summ = 0
    for i in mass:
        summ += i
    return summ / len(mass) if mass else np.nan

def Min(mass):
  if len(mass) == 0:
    return np.nan
  mini = np.inf
  for i in Clean(mass):
    if i < mini:
      mini = i
  return mini

def Max(mass):
  if len(mass) == 0:
    return np.nan
  maxi = -np.inf
  for i in Clean(mass):
    if i > maxi:
      maxi = i
  return maxi

def Median(mass):
  mass = sorted(Clean(mass))
  count = len(mass)
  if count == 0:
    return np.nan
  if count % 2 == 1:
    return mass[count//2]
  return (mass[count//2] + mass[count//2-1])/2

def Quantile(mass, procent):
    mass = sorted(Clean(mass))
    count = len(mass)
    if count == 0:
        return np.nan
    if not 0 <= procent <= 1:
        raise ValueError("Квантиль должен быть от 0 до 1")
    index = (count - 1) * procent
    left = int(index)
    right = left + 1
    if index == left:
        return mass[left]
    return mass[left] + (mass[right] - mass[left]) * (index - left)

def Std(mass):
    mass = Clean(mass)
    count = len(mass)
    if count <= 1:
      return np.nan
    mean = Mean(mass)
    summ = 0
    for i in mass:
      summ += (mean-i)**2
    return (summ/(count-1))**0.5

def Describe(mass):
  count = Count(mass)
  mini = Min(mass)
  maxi = Max(mass)
  meani = Mean(mass)
  mediani = Median(mass)
  stdi = Std(mass)
  q25 = Quantile(mass, 0.25)
  q75 = Quantile(mass, 0.75)
  iqr = q75 - q25
  return {
        "count": count,
        "min": mini,
        "max": maxi,
        "mean": meani,
        "median": mediani,
        "std": stdi,
        "Q1": q25,
        "Q3": q75,
        "IQR": iqr
  }

df_stat = pd.DataFrame({
    "A": Describe(group_A),
    "B": Describe(group_B),
    "C": Describe(group_C),
    "sepal_length": Describe(df_iris["sepal_length"]),
    "sepal_width": Describe(df_iris["sepal_width"]),
    "petal_width": Describe(df_iris["petal_width"]),
    "petal_length_setosa": Describe(df_iris[df_iris["species"]=="setosa"]["petal_length"]),
    "petal_length_versicolor": Describe(df_iris[df_iris["species"]=="versicolor"]["petal_length"]),
    "petal_length_virginica": Describe(df_iris[df_iris["species"]=="virginica"]["petal_length"])
    }).T
df_stat.loc["petal_length"] = Describe(df_iris["petal_length"])
df_stat["R"] = df_stat["max"] - df_stat["min"]
df_stat["count"] = df_stat["count"].astype(int)
df_stat.to_csv("stats.csv")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", None)
print(df_stat)

print(np.round(sorted(group_A)[:5], 2))
print(np.round(sorted(group_A)[-1:-6:-1], 2))

features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
print("Максимальное стандартное отклонение:", df_stat.loc[["A", "B", "C"], "std"].idxmax())
print("Максимальный IQR:", df_stat.loc[features, "IQR"].idxmax())


bins = np.histogram_bin_edges(np.concatenate([group_A, group_B, group_C]), bins=20)
fig = plt.figure(figsize=(8, 15), facecolor="#CA9BA6")
axes = fig.subplots(3, 1)
axes[0].hist(group_A, bins=bins, color="#077B8A", edgecolor="black")
axes[0].axvline(Median(group_A), color="#06B2A1", lw=4, ls="-", label="Медиана")
axes[0].axvline(Mean(group_A), color="#C8DDAF", lw=4, ls=':', label="Среднее")
axes[0].set_title("Распределение group_A")
axes[0].set_xlabel("Значения")
axes[0].set_ylabel("Число наблюдений")
axes[0].legend()
axes[1].hist(group_B, bins=bins, color="#077B8A", edgecolor="black")
axes[1].axvline(Median(group_B), color="#06B2A1", lw=4, ls="-", label="Медиана")
axes[1].axvline(Mean(group_B), color="#C8DDAF", lw=4, ls=':', label="Среднее")
axes[1].set_title("Распределение group_B")
axes[1].set_xlabel("Значения")
axes[1].set_ylabel("Число наблюдений")
axes[1].legend()
axes[2].hist(group_C, bins=bins, color="#077B8A", edgecolor="black")
axes[2].axvline(Median(group_C), color="#06B2A1", lw=4, ls="-", label="Медиана")
axes[2].axvline(Mean(group_C), color="#C8DDAF", lw=4, ls=':', label="Среднее")
axes[2].set_title("Распределение group_C")
axes[2].set_xlabel("Значения")
axes[2].set_ylabel("Число наблюдений")
axes[2].legend()
plt.tight_layout()
plt.savefig("hist1.png")
plt.show()


fig = plt.figure(figsize=(8, 15), facecolor="#CA9BA6")
axes = fig.subplots(3, 1)
axes[0].hist(group_C, bins=5, color="#077B8A", edgecolor="black")
axes[0].set_title("Распределение group_C, 5 интервалов")
axes[0].set_xlabel("Значения")
axes[0].set_ylabel("Число наблюдений")
axes[1].hist(group_C, bins=15, color="#077B8A", edgecolor="black")
axes[1].set_title("Распределение group_C, 15 интервалов")
axes[1].set_xlabel("Значения")
axes[1].set_ylabel("Число наблюдений")
axes[2].hist(group_C, bins=40, color="#077B8A", edgecolor="black")
axes[2].set_title("Распределение group_C, 40 интервалов")
axes[2].set_xlabel("Значения")
axes[2].set_ylabel("Число наблюдений")
plt.tight_layout()
plt.savefig("hist2.png")
plt.show()


plt.figure(figsize=(8, 6), facecolor="#CA9BA6")
counts = df_iris["species"].value_counts()
colors = ["#06B2A1", "#077B8A", "#C8DDAF"]
plt.bar(counts.index, counts, color=colors, edgecolor="black")
for i in range(len(counts)):
    plt.text(i, counts.iloc[i],
             f"{counts.iloc[i]} ({counts.iloc[i] / len(df_iris):.1%})",
             ha="center", va="bottom")
plt.title("Количество растений каждого вида Iris")
plt.xlabel("Вид ириса")
plt.ylabel("Количество растений")
plt.tight_layout()
plt.savefig("barplot.png")
plt.show()



plt.figure(figsize=(8, 5), facecolor="#CA9BA6")
setosa = df_iris[df_iris["species"] == "setosa"]["petal_length"]
versicolor = df_iris[df_iris["species"] == "versicolor"]["petal_length"]
virginica = df_iris[df_iris["species"] == "virginica"]["petal_length"]
colors = ["#06B2A1", "#077B8A", "#C8DDAF"]
boxes = plt.boxplot([setosa, versicolor, virginica],
                    patch_artist=True, whis=1.5,
                    medianprops={"color": "black", "linewidth": 2})
for i in range(3):
    boxes["boxes"][i].set_facecolor(colors[i])
plt.xticks([1, 2, 3], ["setosa", "versicolor", "virginica"])
plt.title("Распределение длины лепестка по видам Iris")
plt.xlabel("Вид ириса")
plt.ylabel("Длина лепестка, см")
plt.tight_layout()
plt.savefig("boxplot.png")
plt.show()



plt.figure(facecolor="#CA9BA6")
colors = {
    "setosa": "#06B2A1",
    "versicolor": "#077B8A",
    "virginica": "#C8DDAF"
}
for species, group in df_iris.groupby("species"):
    plt.scatter(data=group, x="petal_length", y="petal_width", color=colors[species], label=species)
plt.legend(title="Вид ириса")
plt.title("Диаграмма рассеивания по petal_length и petal_width")
plt.xlabel("Длина лепестка, см")
plt.ylabel("Ширина лепестка, см")
plt.tight_layout()
plt.savefig("scatterplot.png")
plt.show()



style = dict(paper_bgcolor="#CA9BA6", plot_bgcolor="white", font=dict(color="black", size=13),
             template="simple_white")

fig = make_subplots(rows=1, cols=3, subplot_titles=["5 интервалов", "15 интервалов", "40 интервалов"])
for col, k in enumerate([5, 15, 40], 1):
    freq, edges = np.histogram(group_C, bins=k)
    fig.add_trace(go.Bar(x=(edges[:-1]+edges[1:])/2, y=freq, width=np.diff(edges),
                         marker_color="#077B8A", marker_line_width=1,
                         marker_line_color="black", customdata=list(zip(edges[:-1], edges[1:])),
                         hovertemplate="%{customdata[0]:.2f} … %{customdata[1]:.2f}<br>Число: %{y}<extra></extra>"),
                  row=1, col=col)
    fig.update_xaxes(range=[edges[0], edges[-1]], title_text="Значение C", row=1, col=col)
fig.update_yaxes(title_text="Число наблюдений", row=1, col=1)
fig.update_xaxes(showline=True, mirror=True, linecolor="black")
fig.update_yaxes(showline=True, mirror=True, linecolor="black")
fig.update_layout(**style, margin=dict(l=65, r=25, t=100, b=65), title="Выборка C при разном числе интервалов", showlegend=False, height=450)
fig.update_layout(title_x=0.5, title_xanchor="center")
fig.write_html("hist_C.html")
fig.show()


fig = go.Figure()
for species, group in df_iris.groupby("species"):
    fig.add_trace(go.Scatter(x=group["petal_length"], y=group["petal_width"],
                             mode="markers", name=species,
                             marker=dict(color=colors[species], size=9, line=dict(width=0.6, color="black"))))
fig.update_xaxes(showline=True, mirror=True, linecolor="black")
fig.update_yaxes(showline=True, mirror=True, linecolor="black")
fig.update_layout(**style, height=490, margin=dict(l=70, r=30, t=65, b=65),
                  legend=dict(x=0.02, y=0.98, bgcolor="white", bordercolor="black", borderwidth=1),
                  title="Размеры лепестка по видам Iris", legend_title="Вид",
                  xaxis_title="Длина лепестка, см", yaxis_title="Ширина лепестка, см")
fig.update_layout(title_x=0.5, title_xanchor="center")
fig.write_html("scatter.html")
fig.show()


corr = df_iris[features].corr(method="pearson")
fig = go.Figure(go.Heatmap(z=corr.to_numpy().tolist(), x=features, y=features,
                           zmin=-1, zmax=1, colorscale=["#903D57", "white", "#077B8A"], xgap=2, ygap=2,
                           texttemplate="%{z:.2f}", colorbar_title="r",
                           hovertemplate="%{x} и %{y}<br>r = %{z:.4f}<extra></extra>"))
fig.update_layout(**style, margin=dict(l=125, r=45, t=65, b=80), title="Корреляции Пирсона для 150 ирисов", height=510,
                  xaxis_title="Признак", yaxis_title="Признак", yaxis_autorange="reversed")
fig.update_layout(title_x=0.5, title_xanchor="center")
fig.write_html("correlation.html")
fig.show()

max_corr = 0
for i in range(4):
    for j in range(i+1, 4):
        if abs(corr.iloc[i, j]) > abs(max_corr):
            max_corr = corr.iloc[i, j]
            first = features[i]
            second = features[j]

print(first, second, round(max_corr, 4))

colors = ["#06B2A1", "#077B8A", "#C8DDAF"]

def ECDF(groups, labels, title, xlabel, filename):
    plt.figure(figsize=(10, 6), facecolor="#CA9BA6")
    left = min(Min(group) for group in groups) - 0.3
    right = max(Max(group) for group in groups) + 0.3
    plt.axhline(0.5, color="black", ls=":", lw=1.5)

    if filename == "ecdf_iris.png":
        plt.axvline(4, color="black", ls=":", label="4 см")

    for i in range(3):
        x = sorted(groups[i])
        n = len(x)
        y = [j/n for j in range(n+1)]
        med = Median(x)
        plt.step([left] + x + [right], y + [1], where="post",
                 color=colors[i], lw=3, label=f"{labels[i]}, медиана = {med:.3f}")
        plt.axvline(med, color=colors[i], ls="--", lw=1.5)
        plt.scatter(med, 0.5, color=colors[i], edgecolor="black", zorder=4)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Накопленная доля наблюдений")
    plt.ylim(0, 1.02)
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

ECDF([group_A, group_B, group_C], ["A", "B", "C"],
     "Эмпирические функции распределения A, B и C", "Значения", "ecdf_ABC.png")


groups = [setosa, versicolor, virginica]
species = ["setosa", "versicolor", "virginica"]
ECDF(groups, species, "Распределение длины лепестка по видам Iris",
     "Длина лепестка, см", "ecdf_iris.png")

for i in range(3):
    count = (groups[i] <= 4).sum()
    print(f"{species[i]}: {count} из {len(groups[i])} ({count/len(groups[i]):.0%})")


data = versicolor.to_numpy()
n = len(data)
means = []
medians = []

print("Исходное среднее:", Mean(data))
print("Исходная медиана:", Median(data))

for i in range(1000):
    sample = np.random.choice(data, size=n, replace=True)
    means.append(Mean(sample))
    medians.append(Median(sample))

df_bootstrap = pd.DataFrame({"mean": means, "median": medians})
df_bootstrap.to_csv("bootstrap.csv", index=False)
print(df_bootstrap.head())
print("Стандартное отклонение средних:", round(Std(means), 4))
print("Стандартное отклонение медиан:", round(Std(medians), 4))

bins = np.histogram_bin_edges(means + medians, bins=20)
fig = plt.figure(figsize=(12, 5), facecolor="#CA9BA6")
axes = fig.subplots(1, 2, sharex=True, sharey=True)

axes[0].hist(means, bins=bins, color="#077B8A", edgecolor="black")
axes[0].axvline(Mean(data), color="#C8DDAF", lw=4, ls=":", label="Исходное среднее")
axes[0].set_title("Распределение средних")
axes[0].set_xlabel("Длина лепестка, см")
axes[0].set_ylabel("Число повторов")
axes[0].margins(y=0.16)
axes[0].legend(loc="upper left")

axes[1].hist(medians, bins=bins, color="#077B8A", edgecolor="black")
axes[1].axvline(Median(data), color="#06B2A1", lw=4, ls="-", label="Исходная медиана")
axes[1].set_title("Распределение медиан")
axes[1].set_xlabel("Длина лепестка, см")
axes[1].margins(y=0.16)
axes[1].legend(loc="upper left")

plt.suptitle("Versicolor: 1000 бутстреп-выборок по 50 растений")
plt.tight_layout()
plt.savefig("bootstrap.png")
plt.show()

if Std(medians) > Std(means):
    print("В этих выборках медиана менялась сильнее среднего.")
else:
    print("В этих выборках среднее менялось сильнее медианы.")
