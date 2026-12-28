# Taylor Tool Life ML — Kesici Takım Ömrü Tahmini & Optimizasyonu

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-From%20Scratch%20ML-013243?logo=numpy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%203D-3F4F75?logo=plotly&logoColor=white)

Bu uygulama, **genişletilmiş Taylor takım ömrü denklemini** temel alarak **sıfırdan NumPy ile yazılmış** gradient descent regresyon modeliyle kesici takım ömrünü tahmin eder, model–veri–teori sapmalarını analiz eder ve parametre uzayını etkileşimli 3B yüzey grafikleriyle görselleştirir.

## Ekran Görüntüleri

| Genel Bakış & Tahmin | Model & Gradient Descent |
| :---: | :---: |
| ![Genel Bakış & Tahmin](docs/screenshots/01_genel_bakis.png) | ![Model & Gradient Descent](docs/screenshots/02_model_gd.png) |

| Doğruluk Paneli | 3B Parametre Yüzeyi |
| :---: | :---: |
| ![Doğruluk Paneli](docs/screenshots/03_dogruluk_paneli.png) | ![3B Parametre Yüzeyi](docs/screenshots/04_3b_yuzey.png) |

## Kurulum ve Çalıştırma

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\streamlit run app.py
```

### Doğrulama Testleri

```powershell
.venv\Scripts\python tests\test_core.py
```

## Streamlit Community Cloud ile Ücretsiz Canlıya Alma

1. Bu projeyi GitHub'da public bir repoya (ör. `taylor-tool-life-ml`) yükleyin.
2. [share.streamlit.io](https://share.streamlit.io) adresinde GitHub hesabınızla oturum açın.
3. **Create app** → Reponuzu seçin → **Main file path:** `app.py` → **Deploy** butonuna tıklayın.

*(Koyu tema `.streamlit/config.toml` ve bağımlılıklar `requirements.txt` içinde hazır tanımlıdır.)*

## Düzenlenmiş Gereksinimler

Kullanıcı talebinin netleştirilmiş kapsamı:

1. **Taylor Teoremi**: Genişletilmiş ve normalize Taylor denklemi $V \cdot T^n \cdot (f/f_0)^a \cdot (d/d_0)^b = C$ ($f_0=0.25$ mm/dev, $d_0=2.5$ mm).
2. **Gradient Descent ve Fitting Kontrolü**: Scikit-learn kullanılmadan NumPy ile sıfırdan yazılmış `GD`, `Momentum` ve `Adam` optimizatörleri; `StandardScaler` (yalnızca eğitim setinden fit), L2 regülarizasyonu, öğrenme oranı azalması (lr schedule), doğrulama kaybına göre early stopping, `k-fold CV` otomatik ayarlama (1-SE sadelik kuralı), öğrenme eğrisi ve fitting teşhisi.
3. **Veri Havuzu**: Literatür sabitleri (`data/literature_reference.csv`) + reddetme örneklemeli sentetik veri + literatür anchor noktaları + kullanıcı ölçümleri / CSV içe aktarma.
4. **Sapma ve Doğruluk Paneli**: Teori–model–veri arasındaki % sapmalar, ±20% vurgulu sapma tablosu, histogram, parity grafiği, gauge göstergeleri ile genel doğruluk oranı ve R².
5. **3B Yüzey Grafiği**: `(V, f)`, `(V, d)` ve `(f, d)` eksen çiftleri için 50×50 grid üzerinde model ve yarı saydam teori yüzeyi, yakın veri noktaları, `log10(T)` seçeneği ve 2B kontur grafiği.
6. **3 Kesici Takım Malzemesi**: İş parçası çelik (ör. AISI 1045) kabul edilerek yaygın kullanılan **HSS (M2)**, **Karbür (WC-Co, ISO P)** ve **Seramik (Al2O3 esaslı)** uçlar.
7. **Canlı Güncelleme**: Sisteme form, CSV veya isteğe bağlı sensör simülasyonu ile yeni veri eklendiğinde dosya imzası (`mtime_ns`, `size`) üzerinden önbellek yenilenir, model yeniden eğitilir ve tüm grafikler güncellenir.
8. **Ek Özellikler**: Ters hesap (hedef ömür `T` → gerekli kesme hızı `V`), Gilbert ekonomik optimum takım ömrü (minimum maliyet ve maksimum üretim hızı), düz GD vs iyileştirilmiş GD karşılaştırması ve CSV indirme.

## Veri Kaynakları ve Sınırlama

İnternetten doğrudan indirilebilir, standartlaşmış ve açık bir çok-malzemeli Taylor deney veri seti bulunmamaktadır. Bu nedenle veri havuzu şu üç bileşenden oluşturulmuştur:

- **Literatür Sabitleri (`data/literature_reference.csv`)**: Groover (*Fundamentals of Modern Manufacturing*, Tablo 23.2) ve Kalpakjian kaynaklarından derlenen tipik $n$, $C$ değerleri ve aralıkları.
- **Sentetik Veri (`data/synthetic_dataset.csv`)**: Literatür sabitleri üzerine log-normal ölçüm gürültüsü ve isteğe bağlı aykırı değerler (outlier) eklenerek üretilmiş deney verisi. HSS gibi düşük $n$ değerlerinde aşırı ömür patlamasını engellemek için $1 \le T_{\text{true}} \le 480$ dak aralığıyla reddetme örneklemesi uygulanır. Ayrıca her takım için $f_0, d_0$ referansında $T \in \{5, 15, 30, 60\}$ dak gürültüsüz anchor noktaları eklenir.
- **Kullanıcı Ölçümleri (`data/user_measurements.csv`)**: Arayüzden eklenen, CSV olarak yüklenen veya sensör simülasyonu ile üretilen ölçümler.

> **Sınırlama Notu:** Sentetik veriler teoriye dayalıdır; gerçek atölye sonuçlarında takım kaplaması, soğutma sıvısı, iş parçası sertliği, tezgah rijitliği ve aşınma kriteri (ISO 3685, ör. $VB=0.3$ mm) nedeniyle sapmalar oluşabilir. Gerçek ölçümlerinizi **Veri Havuzu** sekmesinden ekleyerek modeli kendi verinize uyarlayabilirsiniz.

## Model Açıklaması

Taylor denkleminin doğal logaritması alınarak çoklu doğrusal regresyon formuna dönüştürülür:

$$\ln T = \beta_0 + \beta_1 \ln V + \beta_2 \ln(f/f_0) + \beta_3 \ln(d/d_0)$$

- `degree = 1` modelinde öğrenilen katsayılar doğrudan Taylor parametrelerine geri çözülür: $n = -1/\beta_1$, $a = \beta_2/\beta_1$, $b = \beta_3/\beta_1$, $C = \exp(\beta_0 \cdot n)$.
- `degree = 2` seçildiğinde kare ve ikili etkileşim terimleri (toplam 9 özellik) eklenir.
- Kayıp fonksiyonu: $L = \frac{1}{2}\text{MSE} + \frac{\lambda}{2}\|w\|_2^2$ (sabit terim `b` cezalandırılmaz).
- Tüm ekran değerleri $\hat{T} = \exp(\widehat{\ln T})$ ile gerçek dakika ölçeğine çevrilir.
