"""
YETİŞKİNLERDE ACİL SERVİS KULLANIMI: ÖRÜNTÜLER VE TAHMİN

Bölüm 1 (veri madenciliği) : Yetişkinler hangi hastalık ve kullanım profillerine ayrılıyor?
Bölüm 2 (makine öğrenmesi) : Bir yetişkin ertesi yıl acile gider mi?

Girdi : veri_seti.csv  (her satır bir yetişkin; bilgiler 1. yıla, "hedef" sütunu 2. yıla ait)
Çıktı : ekrana yazılan sonuçlar, model.joblib (eğitilmiş model) ve en sonda bir grafik penceresi

Kurulum    : pip install pandas numpy scipy scikit-learn xgboost mlxtend matplotlib joblib
Çalıştırma : python proje.py        -> bütün analiz + model eğitimi + test (yaklaşık 1 dakika)
             python proje.py test   -> kayıtlı modeli yükler, hızlıca test eder, tek tek kişi denetir

Veri kaynağı: MEPS 2022-2024 (ABD, AHRQ) ham dosyaları. Kişi, hastalık ve acil kayıtları
tarafımızdan birleştirildi, değişkenler bu kayıtlardan türetildi.
"""
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from scipy.stats import chi2_contingency, chisquare
from sklearn.base import clone
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import DMatrix, XGBClassifier

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # Türkçe karakterler için
pd.set_option("display.width", 160, "display.max_columns", 20)

KLASOR = Path(__file__).resolve().parent
SEED = 42                                                           # sonuçlar her çalıştırmada aynı çıksın


def baslik(metin):
    print(f"\n{'=' * 90}\n{metin}\n{'=' * 90}")


# ------------------------------------------------------------------------------------------
baslik("VERİ SETİ")
# ------------------------------------------------------------------------------------------
v = pd.read_csv(KLASOR / "veri_seti.csv", dtype={"kisi_id": str, "hane_id": str, "acil_aylari": str})
v["yas_grubu"] = pd.cut(v.yas, [17, 34, 49, 64, 120], labels=["18-34", "35-49", "50-64", "65+"]).astype(str)
v["acil_var"] = (v.acil_1yil > 0).astype(int)
egitim, test = v.panel == 27, v.panel == 28     # Panel 27: 2022 -> 2023   Panel 28: 2023 -> 2024

print(f"{v.shape[0]} yetişkin | tekrar eden kişi: {v.kisi_id.duplicated().sum()}")
print(f"İki panelde ortak hane: {len(set(v.hane_id[egitim]) & set(v.hane_id[test]))}")
print(f"Ertesi yıl acile giden: %{v.hedef.mean() * 100:.1f}")

# Modelin girdileri: kimlik, hedef ve yalnızca Bölüm 1'de kullanılan sütunlar (tani_*, acil_aylari) hariç her şey
X = v.drop(columns=["kisi_id", "hane_id", "panel", "yil", "hedef", "acil_aylari", "yas_grubu", "acil_var"]
           + [c for c in v if c.startswith("tani_")])
X = pd.get_dummies(X, columns=["bolge", "sigorta"], dtype=float)


# ------------------------------------------------------------------------------------------
# MODELİN TESTİ: model.joblib yüklenir ve hiç görmediği Panel 28 kişilerinde denenir
# ------------------------------------------------------------------------------------------
def modeli_test_et():
    kayit = joblib.load(KLASOR / "model.joblib")
    girdi, gercek = X.loc[test, kayit["sutunlar"]].reset_index(drop=True), v.hedef[test].values
    risk = kayit["model"].predict_proba(girdi)[:, 1].astype(float)
    gider = risk >= kayit["esik"]

    baslik("MODELİN TESTİ")
    print("Model ne yapar? Kişinin bu yılki bilgilerine bakıp ERTESİ YIL acile gitme riskini hesaplar.")
    print(f"Risk %{kayit['esik'] * 100:.1f} ve üzerindeyse 'gider', altındaysa 'gitmez' der.\n")
    print(f"Test edilen kişi             : {len(gercek)} (model bu kişileri eğitimde hiç görmedi)")
    print(f"Gerçekte acile giden         : {gercek.sum()} kişi, model {(gider & (gercek == 1)).sum()} tanesini yakaladı (%{gercek[gider].sum() / gercek.sum() * 100:.0f})")
    print(f"Modelin 'gider' dediği       : {gider.sum()} kişi, {gercek[gider].sum()} tanesi gerçekten gitti (%{gercek[gider].mean() * 100:.0f})")
    print(f"Modelin 'gitmez' dediği      : {(~gider).sum()} kişi, {(gercek[~gider] == 0).sum()} tanesi gerçekten gitmedi (%{(1 - gercek[~gider].mean()) * 100:.0f})")
    print(f"Rastgele seçilse 'gider' için isabet: %{gercek.mean() * 100:.0f}")
    print(f"ROC-AUC                      : {roc_auc_score(gercek, risk):.3f}  (0,5 = yazı tura, 1 = kusursuz)")

    sec = np.sort(np.random.default_rng(SEED).choice(len(gercek), 10, replace=False))
    print("\nRastgele seçilen 10 kişi:")
    print(pd.DataFrame({"kişi no": sec, "yaş": girdi.yas[sec].values, "kronik hast.": girdi.kronik_sayisi[sec].values,
                        "bu yıl acil": girdi.acil_1yil[sec].values, "risk %": (risk[sec] * 100).round(1),
                        "tahmin": np.where(gider[sec], "gider", "gitmez"), "gerçek": np.where(gercek[sec] == 1, "gitti", "gitmedi"),
                        "sonuç": np.where(gider[sec] == (gercek[sec] == 1), "doğru", "yanlış")}).to_string(index=False))
    return kayit, girdi, gercek, risk, gider


def kisi_dene(kayit, girdi, gercek, risk, gider):
    """Klavyeden kişi numarası alıp o kişinin tahminini ve nedenlerini gösterir."""
    while True:
        try:
            no = input(f"\nDenemek istediğiniz kişi no (0-{len(girdi) - 1}, çıkmak için Enter): ").strip()
        except EOFError:
            return
        if not no:
            return
        if not no.isdecimal() or int(no) >= len(girdi):
            print("Geçerli bir numara girin.")
            continue
        no = int(no)
        k = girdi.iloc[no]
        print(f"Yaş {k.yas:.0f} | {'kadın' if k.kadin else 'erkek'} | kronik hastalık {k.kronik_sayisi:.0f} | "
              f"muayene {k.muayene_1yil:.0f} | reçete {k.recete_1yil:.0f} | yatış {k.yatis_1yil:.0f} | acil {k.acil_1yil:.0f}")
        print(f"Risk: %{risk[no] * 100:.1f} -> Tahmin: {'GİDER' if gider[no] else 'GİTMEZ'} | "
              f"Gerçek: {'GİTTİ' if gercek[no] else 'GİTMEDİ'}")
        if hasattr(kayit["model"], "get_booster"):                  # XGBoost: tahmini en çok etkileyen bilgiler
            etki = pd.Series(kayit["model"].get_booster().predict(DMatrix(girdi.iloc[[no]]), pred_contribs=True)[0, :-1], index=girdi.columns)
            print("Riski artıran:", ", ".join(etki[etki > 0].nlargest(3).index) or "-")
            print("Riski azaltan:", ", ".join(etki[etki < 0].nsmallest(3).index) or "-")


if "test" in sys.argv[1:]:
    if not (KLASOR / "model.joblib").exists():
        sys.exit("model.joblib bulunamadı. Önce 'python proje.py' çalıştırın.")
    kisi_dene(*modeli_test_et())
    sys.exit()

# ##########################################################################################
#                       BÖLÜM 1: ÖRÜNTÜLER (VERİ MADENCİLİĞİ)
# ##########################################################################################
baslik("1.1  Yaş gruplarına göre hastalık kaydı olanlar (%)")
yas_hastalik = v.groupby("yas_grubu")[["hs_endokrin", "hs_dolasim", "hs_kas_iskelet", "hs_sinir"]].mean() * 100
yas_hastalik.columns = ["Endokrin/metabolik", "Dolaşım", "Kas-iskelet", "Sinir sistemi"]
print(yas_hastalik.round(1))

# ------------------------------------------------------------------------------------------
baslik("1.2  Demografi ve acil kullanımı (ki-kare testi, Cramér's V, yaşa göre standart oran)")
# ------------------------------------------------------------------------------------------
v["egitim"] = pd.cut(v.egitim_yil, [-1, 11, 12, 15, 17],
                     labels=["1 Lise altı", "2 Lise", "3 Üniv. terk/2 yıl", "4 4 yıl ve üstü"]).astype(object)
v["gelir"] = v.gelir_duzeyi.map({1: "1 Yoksul", 2: "2 Yoksula yakın", 3: "3 Düşük", 4: "4 Orta", 5: "5 Yüksek"})
yas_payi = v.yas_grubu.value_counts(normalize=True)
for sutun in ["yas_grubu", "egitim", "bolge", "gelir"]:
    capraz = pd.crosstab(v[sutun], v.acil_var)
    ki2, p, _, _ = chi2_contingency(capraz)
    cramer_v = np.sqrt(ki2 / capraz.values.sum())                   # 0,1 altı: zayıf ilişki
    tablo = pd.DataFrame({"kişi": capraz.sum(axis=1), "acile giden %": v.groupby(sutun).acil_var.mean() * 100})
    if sutun != "yas_grubu":
        tablo["yaşa göre std %"] = v.groupby([sutun, "yas_grubu"]).acil_var.mean().unstack().mul(yas_payi).sum(axis=1) * 100
    print(f"\n{sutun}: p = {p:.2g} | Cramér's V = {cramer_v:.3f}\n{tablo.round(1)}")

# ------------------------------------------------------------------------------------------
baslik("1.3  Zaman ve tekrar başvuru")
# ------------------------------------------------------------------------------------------
ay_sayi = v.acil_aylari.dropna().str.split().explode().astype(int).value_counts().sort_index()
gun = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
_, p_ay = chisquare(ay_sayi, ay_sayi.sum() * gun / gun.sum())       # beklenen: ayın gün sayısıyla orantılı
print("Aylara göre acil başvurusu:", ay_sayi.to_dict(), f"| p = {p_ay:.3f}")
tekrar = v.groupby(v.acil_1yil.clip(upper=3).astype(int)).hedef.agg(["size", "mean"])
tekrar.index = ["0", "1", "2", "3+"]
tekrar.columns = ["kişi", "ertesi yıl acil %"]
tekrar["ertesi yıl acil %"] *= 100
print("\nİlk yıldaki acil başvuru sayısına göre:\n", tekrar.round(1))

# ------------------------------------------------------------------------------------------
baslik("1.4  Kümeleme (Panel 27 ile kuruldu, Panel 28'e uygulandı)")
# ------------------------------------------------------------------------------------------
# Sayım değişkenleri çarpık olduğu için log(1+x) alındı. Ertesi yılın bilgisi kümelemeye girmedi.
K = pd.DataFrame({"yas": v.yas, "kronik": v.kronik_sayisi,
                  "genel_saglik": v.genel_saglik.fillna(v.genel_saglik[egitim].median()),
                  "farkli_sistem": v.farkli_sistem, "muayene": np.log1p(v.muayene_1yil + v.poliklinik_1yil),
                  "recete": np.log1p(v.recete_1yil), "acil": np.log1p(v.acil_1yil), "yatis": np.log1p(v.yatis_1yil)})
olcek = StandardScaler().fit(K[egitim])
K27 = olcek.transform(K[egitim])

kume_modeli = {k: KMeans(k, n_init=10, random_state=SEED).fit(K27) for k in range(2, 9)}
sil = {k: silhouette_score(K27, m.labels_) for k, m in kume_modeli.items()}
print("Küme sayısına göre silhouette:", {k: round(float(s), 3) for k, s in sil.items()})
en_iyi_k = max(sil, key=sil.get)
km = kume_modeli[en_iyi_k]

ward = AgglomerativeClustering(en_iyi_k).fit_predict(K27)
print(f"K-Means  (k={en_iyi_k}): silhouette = {sil[en_iyi_k]:.3f}")
print(f"Ward     (k={en_iyi_k}): silhouette = {silhouette_score(K27, ward):.3f} | "
      f"K-Means ile uyum (ARI) = {adjusted_rand_score(km.labels_, ward):.2f}")
for eps in (0.8, 1.0, 1.2):
    e = DBSCAN(eps=eps, min_samples=12).fit_predict(K27)
    ic = e >= 0                                                     # -1 = gürültü
    print(f"DBSCAN (eps={eps}): silhouette = {silhouette_score(K27[ic], e[ic]):.3f} | "
          f"küme = {e.max() + 1} | gürültü = %{(~ic).mean() * 100:.1f}")

# Kümeleri içeriklerine göre adlandır
ozet = v[egitim].groupby(km.labels_)[["yatis_1yil", "muayene_1yil"]].mean()
yatan = ozet.yatis_1yil.idxmax()
az = ozet.muayene_1yil.drop(yatan).idxmin()
v["kume"] = pd.Series(km.predict(olcek.transform(K)), index=v.index).map(lambda i: "Hastaneye yatmış" if i == yatan else "Az kullanan" if i == az else "Kronik takipli")

SIRA = ["Az kullanan", "Kronik takipli", "Hastaneye yatmış"]
profil = v.groupby("kume").agg(kisi=("yas", "size"), yas=("yas", "mean"), kronik=("kronik_sayisi", "mean"),
                               muayene=("muayene_1yil", "mean"), recete=("recete_1yil", "mean"),
                               yatis=("yatis_1yil", "mean"), ertesi_yil_acil=("hedef", lambda s: s.mean() * 100)).loc[SIRA]
print("\nKüme profilleri:\n", profil.round(2))
kume_panel = v.pivot_table(index="kume", columns="panel", values="hedef").loc[SIRA] * 100
print("\nErtesi yıl acile giden % (profiller farklı kişilerde de tekrarlanıyor mu?):\n", kume_panel.round(1))

# ------------------------------------------------------------------------------------------
baslik("1.5  Birlikte görülen hastalıklar (Apriori)")
# ------------------------------------------------------------------------------------------
sepet = v.filter(like="tani_").astype(bool)
sepet.columns = sepet.columns.str.replace("tani_", "")
kurallar = association_rules(apriori(sepet, min_support=0.01, use_colnames=True), metric="confidence", min_threshold=0.4)
kurallar = kurallar[(kurallar.lift >= 1.5) & (kurallar.consequents.map(len) == 1)].sort_values("lift", ascending=False)


def lift(alt, sol, sag):
    """Bir alt grupta 'sol -> sag' kuralının lift değeri."""
    var = alt[list(sol)].all(axis=1)
    return (var & alt[sag]).mean() / (var.mean() * alt[sag].mean())


yasli = v.yas >= 65                                                 # ilişki yalnızca yaştan mı geliyor?
kurallar["lift_65_alti"] = [lift(sepet[~yasli], a, next(iter(c))) for a, c in zip(kurallar.antecedents, kurallar.consequents)]
kurallar["lift_65_ustu"] = [lift(sepet[yasli], a, next(iter(c))) for a, c in zip(kurallar.antecedents, kurallar.consequents)]
kurallar["eger"] = kurallar.antecedents.map(lambda s: " + ".join(sorted(s)))
kurallar["o_zaman"] = kurallar.consequents.map(lambda s: next(iter(s)))
print(f"{len(kurallar)} kural bulundu. Sunumdaki örnekler:")
ORNEK = [("depresyon", "anksiyete"), ("anksiyete + uyku_bozuklugu", "depresyon"), ("dehb", "depresyon"),
         ("hipertansiyon + tip2_diyabet", "yuksek_kolesterol"), ("tip2_diyabet + yuksek_kolesterol", "hipertansiyon"),
         ("koroner_kalp", "yuksek_kolesterol")]
print(kurallar.set_index(["eger", "o_zaman"]).loc[ORNEK, ["support", "confidence", "lift", "lift_65_alti", "lift_65_ustu"]].round(3))

# ##########################################################################################
#                       BÖLÜM 2: TAHMİN (MAKİNE ÖĞRENMESİ)
# ##########################################################################################
X_egt, y_egt, hane = X[egitim], v.hedef[egitim], v.hane_id[egitim]
X_test, y_test = X[test], v.hedef[test]

# ------------------------------------------------------------------------------------------
baslik("2.1  Model seçimi (yalnızca Panel 27, 5 katlı çapraz doğrulama)")
# ------------------------------------------------------------------------------------------
# Aynı hanedeki kişiler hep aynı katta. Hedefin %15'i pozitif olduğu için ölçüt PR-AUC.
print(f"Girdi sayısı: {X.shape[1]} | eğitim: {len(X_egt)} kişi | test: {len(X_test)} kişi  (yaklaşık 1 dakika sürer)")
katlar = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_egt, y_egt, hane))


def doldur():
    return SimpleImputer(strategy="median", add_indicator=True)


ADAYLAR = {
    "XGBoost": (XGBClassifier(subsample=0.8, colsample_bytree=0.6, min_child_weight=5, reg_lambda=5, random_state=SEED, n_jobs=6),
                {"max_depth": [2, 3, 4], "learning_rate": [0.03], "n_estimators": [150, 300, 500]}),
    "Random Forest": (make_pipeline(doldur(), RandomForestClassifier(300, random_state=SEED, n_jobs=6)),
                      {"randomforestclassifier__min_samples_leaf": [5, 10, 20],
                       "randomforestclassifier__max_features": [0.1, 0.2, 0.3]}),
    "Lojistik Regresyon": (make_pipeline(doldur(), StandardScaler(), LogisticRegression(max_iter=5000)),
                           {"logisticregression__C": [0.003, 0.01, 0.03, 0.1, 1]}),
    "k-NN": (make_pipeline(doldur(), StandardScaler(), KNeighborsClassifier()),
             {"kneighborsclassifier__n_neighbors": [25, 50, 100, 200]}),
    "Karar Ağacı": (make_pipeline(doldur(), DecisionTreeClassifier(random_state=SEED)),
                    {"decisiontreeclassifier__max_depth": [3, 4, 5, 7], "decisiontreeclassifier__min_samples_leaf": [25, 50, 100]}),
}
modeller, sonuc = {}, {}
for ad, (aday, ayarlar) in ADAYLAR.items():
    arama = GridSearchCV(aday, ayarlar, cv=katlar, scoring="average_precision").fit(X_egt, y_egt)
    modeller[ad] = arama.best_estimator_
    # Karar eşiği: Panel 27 çapraz doğrulama tahminlerinde F1'i en yüksek yapan değer
    p_cv = cross_val_predict(clone(modeller[ad]), X_egt, y_egt, cv=katlar, method="predict_proba")[:, 1]
    kes, duy, esikler = precision_recall_curve(y_egt, p_cv)
    f1 = 2 * kes * duy / np.maximum(kes + duy, 1e-9)
    sonuc[ad] = {"PR-AUC (eğitim)": arama.best_score_, "eşik": esikler[f1[:-1].argmax()]}
    print(f"  {ad:<20} en iyi ayar: { {k.split('__')[-1]: d for k, d in arama.best_params_.items()} }")
SECILEN = max(sonuc, key=lambda k: sonuc[k]["PR-AUC (eğitim)"])
print("Seçilen model:", SECILEN)

# ------------------------------------------------------------------------------------------
baslik("2.2  Test (Panel 28: farklı kişiler, sonraki yıl)")
# ------------------------------------------------------------------------------------------
olasilik = {ad: m.predict_proba(X_test)[:, 1] for ad, m in modeller.items()}
olasilik["Basit kural: bu yıl gitti mi?"] = v.acil_var[test].astype(float).values
sonuc["Basit kural: bu yıl gitti mi?"] = {"eşik": 0.5}
for ad, p in olasilik.items():
    tahmin = p >= sonuc[ad]["eşik"]
    sonuc[ad] |= {"PR-AUC (test)": average_precision_score(y_test, p), "ROC-AUC (test)": roc_auc_score(y_test, p),
                  "F1": f1_score(y_test, tahmin), "kesinlik": precision_score(y_test, tahmin), "duyarlılık": recall_score(y_test, tahmin)}
print(pd.DataFrame(sonuc).T.round(3))
print(f"\nKarşılaştırma: herkese 'gitmez' diyen modelin doğruluğu %{(1 - y_test.mean()) * 100:.1f}, PR-AUC değeri {y_test.mean():.3f}")

model, P, ESIK = modeller[SECILEN], olasilik[SECILEN], sonuc[SECILEN]["eşik"]
print("\nKarmaşıklık matrisi (satır: gerçek, sütun: tahmin)\n",
      pd.DataFrame(confusion_matrix(y_test, P >= ESIK), index=["gitmedi", "gitti"], columns=["gitmez", "gider"]))

# %95 güven aralığı: haneler yeniden örneklenerek (bootstrap)
rng, y = np.random.default_rng(SEED), y_test.values
gruplar = list(pd.Series(np.arange(len(y))).groupby(v.hane_id[test].values).indices.values())
roc, fark = [], []
for _ in range(500):
    i = np.concatenate([gruplar[g] for g in rng.integers(0, len(gruplar), len(gruplar))])
    roc.append(roc_auc_score(y[i], P[i]))
    fark.append(roc[-1] - roc_auc_score(y[i], olasilik["Lojistik Regresyon"][i]))
print("\nROC-AUC %95 güven aralığı:", np.percentile(roc, [2.5, 97.5]).round(3))
print("Lojistik regresyonla farkın %95 güven aralığı:", np.percentile(fark, [2.5, 97.5]).round(3))

# ------------------------------------------------------------------------------------------
baslik("2.3  Risk grupları")
# ------------------------------------------------------------------------------------------
risk = pd.DataFrame({"gercek": y, "tahmin": P.astype(float)})
risk["dilim"] = pd.qcut(risk.tahmin.rank(method="first"), 10, labels=range(1, 11)).astype(int)
dilim = risk.groupby("dilim").mean() * 100
print("Risk dilimine göre ertesi yıl acile giden % (10 = en riskli)\n", dilim.round(1).T)
sirali = risk.sort_values("tahmin", ascending=False).gercek
for q in (10, 20, 30):
    print(f"En riskli %{q} içindeki kişiler, ertesi yıl acile gidenlerin %{sirali.head(len(risk) * q // 100).sum() / y.sum() * 100:.0f} kadarını içeriyor")

# ------------------------------------------------------------------------------------------
baslik("2.4  Hangi bilgiler işe yarıyor?")
# ------------------------------------------------------------------------------------------
# SHAP değerleri XGBoost'un kendi hesabıyla alınıyor. Neden-sonuç ilişkisi göstermez.
shap = modeller["XGBoost"].get_booster().predict(DMatrix(X_test), pred_contribs=True)[:, :-1]
onem = pd.Series(np.abs(shap).mean(axis=0), index=X.columns).sort_values(ascending=False)
print("Ortalama mutlak SHAP değeri:\n", onem.head(8).round(3).to_string())


def pr_auc(veri):
    """Seçilen modeli verilen değişkenlerle yeniden eğitip test PR-AUC değerini döndürür."""
    return average_precision_score(y_test, clone(model).fit(veri[egitim], y_egt).predict_proba(veri[test])[:, 1])


acil_sutunlari = [c for c in X if c.startswith("acil")] + ["son_acil_ay", "sik_acil"]
kumeli = X.join(pd.get_dummies(v.kume, prefix="kume", dtype=float).rename(columns=lambda c: c.replace(" ", "_")))
katki = {"tüm değişkenler": pr_auc(X), "acil geçmişi çıkarılınca": pr_auc(X.drop(columns=acil_sutunlari)),
         "Bölüm 1 kümeleri eklenince": pr_auc(kumeli)}
print("\nTest PR-AUC:", {k: round(float(d), 3) for k, d in katki.items()})

# ------------------------------------------------------------------------------------------
baslik("2.5  Model herkes için aynı mı çalışıyor?")
# ------------------------------------------------------------------------------------------
t = v[test].assign(p=P, isaret=P >= ESIK)
altgrup = {ad: {"kişi": len(g), "gerçek %": g.hedef.mean() * 100, "ROC-AUC": roc_auc_score(g.hedef, g.p),
                "yakalanan %": recall_score(g.hedef, g.isaret) * 100}
           for s in ("yas_grubu", "sigorta") for ad, g in t.groupby(s)}
print(pd.DataFrame(altgrup).T.round(3))

# Modeli kaydet, sonra dosyadan geri yükleyip test et
joblib.dump({"model": model, "esik": float(ESIK), "sutunlar": list(X.columns)}, KLASOR / "model.joblib")
modeli_test_et()
print("\nModel model.joblib dosyasına kaydedildi. Tek tek kişi denemek için: python proje.py test")

# ------------------------------------------------------------------------------------------
# GRAFİKLER (pencere kapatılınca program biter)
# ------------------------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
yas_hastalik.plot(ax=ax[0, 0], marker="o", title="Yaşa göre hastalık kaydı (%)", xlabel="")
kume_panel.plot.bar(ax=ax[0, 1], rot=0, title="Profillere göre ertesi yıl acile giden (%)", xlabel="", color=["#248F8B", "#E0A84B"])
dilim.plot.bar(ax=ax[1, 0], rot=0, title="Risk dilimine göre ertesi yıl acile giden (%)", xlabel="10 = en riskli", color=["#248F8B", "#E0A84B"])
onem.head(8)[::-1].plot.barh(ax=ax[1, 1], title="Modelin en çok kullandığı bilgiler (SHAP)", color="#248F8B")
plt.tight_layout()
plt.show()
