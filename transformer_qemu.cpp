// Programme de mesure de latence d'inference du Transformer Encodeur
// sur ARM64 (Cortex-A53) sous QEMU.
// Reprend l'architecture decrite en section 2.3.2 du memoire :
// 2 blocs d'attention, 4 tetes, dimension cle 64, GlobalAveragePooling1D,
// Dense(32), Dense(1). Poids places (non entraines) : l'objectif de ce
// programme est de mesurer un temps d'execution reel representatif de la
// charge de calcul de l'architecture, pas de reproduire une prediction
// entrainee (aucun poids reel n'est disponible hors de l'environnement
// d'entrainement Python/TensorFlow original).

#include <iostream>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>
#include <array>

constexpr int WINDOW      = 30;
constexpr int NUM_HEADS   = 4;
constexpr int KEY_DIM     = 64;
constexpr int FF_DIM      = 64;
constexpr int NUM_BLOCKS  = 2;
constexpr int DENSE1_DIM  = 32;

typedef int32_t fixed_t;
constexpr int FRAC_BITS = 12;
constexpr int32_t SCALE = 1 << FRAC_BITS;

inline fixed_t to_fixed(double x) { return static_cast<fixed_t>(x * SCALE); }
inline double  to_double(fixed_t x) { return static_cast<double>(x) / SCALE; }
inline fixed_t fmul(fixed_t a, fixed_t b) {
    return static_cast<fixed_t>((static_cast<int64_t>(a) * b) >> FRAC_BITS);
}
inline fixed_t relu(fixed_t x) { return x > 0 ? x : 0; }

// Poids places (deterministes, non entraines) pour charger l'architecture
inline fixed_t placeholder_w(int seed) {
    return to_fixed(0.05 * std::sin(0.37 * seed + 1.0));
}

struct AttentionBlock {
    // Projections Q,K,V : dimension d_model(1) -> KEY_DIM, par tete
    fixed_t Wq[NUM_HEADS][KEY_DIM], bq[NUM_HEADS][KEY_DIM];
    fixed_t Wk[NUM_HEADS][KEY_DIM], bk[NUM_HEADS][KEY_DIM];
    fixed_t Wv[NUM_HEADS][KEY_DIM], bv[NUM_HEADS][KEY_DIM];
    // Projection de sortie : concat(NUM_HEADS*KEY_DIM) -> d_model(1)
    fixed_t Wo[NUM_HEADS * KEY_DIM], bo;
    // Feed-forward : d_model(1) -> FF_DIM -> d_model(1)
    fixed_t Wff1[FF_DIM], bff1[FF_DIM];
    fixed_t Wff2[FF_DIM], bff2;

    AttentionBlock(int seed_base) {
        int s = seed_base;
        for (int h = 0; h < NUM_HEADS; h++)
            for (int k = 0; k < KEY_DIM; k++) {
                Wq[h][k] = placeholder_w(s++); bq[h][k] = placeholder_w(s++);
                Wk[h][k] = placeholder_w(s++); bk[h][k] = placeholder_w(s++);
                Wv[h][k] = placeholder_w(s++); bv[h][k] = placeholder_w(s++);
            }
        for (int j = 0; j < NUM_HEADS * KEY_DIM; j++) Wo[j] = placeholder_w(s++);
        bo = placeholder_w(s++);
        for (int j = 0; j < FF_DIM; j++) {
            Wff1[j] = placeholder_w(s++); bff1[j] = placeholder_w(s++);
            Wff2[j] = placeholder_w(s++);
        }
        bff2 = placeholder_w(s++);
    }

    // Applique le bloc sur une sequence x[WINDOW] (d_model=1), renvoie la sortie
    void apply(fixed_t x[WINDOW], fixed_t out[WINDOW]) const {
        static fixed_t Q[NUM_HEADS][WINDOW][KEY_DIM];
        static fixed_t K[NUM_HEADS][WINDOW][KEY_DIM];
        static fixed_t V[NUM_HEADS][WINDOW][KEY_DIM];

        // Projections Q, K, V (d_model=1 -> KEY_DIM par tete)
        for (int h = 0; h < NUM_HEADS; h++)
            for (int t = 0; t < WINDOW; t++)
                for (int k = 0; k < KEY_DIM; k++) {
                    Q[h][t][k] = fmul(x[t], Wq[h][k]) + bq[h][k];
                    K[h][t][k] = fmul(x[t], Wk[h][k]) + bk[h][k];
                    V[h][t][k] = fmul(x[t], Wv[h][k]) + bv[h][k];
                }

        double scale = 1.0 / std::sqrt(static_cast<double>(KEY_DIM));
        static fixed_t attn_out[WINDOW][NUM_HEADS * KEY_DIM];

        for (int h = 0; h < NUM_HEADS; h++) {
            for (int t1 = 0; t1 < WINDOW; t1++) {
                // Scores d'attention (echelle reelle pour la stabilite du softmax)
                double scores[WINDOW];
                double maxscore = -1e18;
                for (int t2 = 0; t2 < WINDOW; t2++) {
                    int64_t acc = 0;
                    for (int k = 0; k < KEY_DIM; k++)
                        acc += static_cast<int64_t>(Q[h][t1][k]) * K[h][t2][k];
                    double s = (static_cast<double>(acc) / (SCALE * SCALE)) * scale;
                    scores[t2] = s;
                    if (s > maxscore) maxscore = s;
                }
                // Softmax (reel, comme le fait effectivement l'inference logicielle)
                double sumexp = 0.0;
                for (int t2 = 0; t2 < WINDOW; t2++) {
                    scores[t2] = std::exp(scores[t2] - maxscore);
                    sumexp += scores[t2];
                }
                for (int t2 = 0; t2 < WINDOW; t2++) scores[t2] /= sumexp;

                // Somme ponderee par les probabilites d'attention
                for (int k = 0; k < KEY_DIM; k++) {
                    double acc = 0.0;
                    for (int t2 = 0; t2 < WINDOW; t2++)
                        acc += scores[t2] * to_double(V[h][t2][k]);
                    attn_out[t1][h * KEY_DIM + k] = to_fixed(acc);
                }
            }
        }

        // Projection de sortie + residuel
        static fixed_t res[WINDOW];
        for (int t = 0; t < WINDOW; t++) {
            fixed_t y = bo;
            for (int j = 0; j < NUM_HEADS * KEY_DIM; j++)
                y += fmul(attn_out[t][j], Wo[j]);
            res[t] = y + x[t]; // connexion residuelle (LayerNorm omise : d_model=1)
        }

        // Feed-forward (Conv1D(64,1) relu -> Conv1D(1,1)) + residuel
        for (int t = 0; t < WINDOW; t++) {
            fixed_t ff1[FF_DIM];
            for (int j = 0; j < FF_DIM; j++)
                ff1[j] = relu(fmul(res[t], Wff1[j]) + bff1[j]);
            fixed_t y2 = bff2;
            for (int j = 0; j < FF_DIM; j++)
                y2 += fmul(ff1[j], Wff2[j]);
            out[t] = y2 + res[t];
        }
    }
};

struct TransformerModel {
    std::array<AttentionBlock, NUM_BLOCKS> blocks;
    fixed_t Wd1[DENSE1_DIM], bd1[DENSE1_DIM];
    fixed_t Wd2[DENSE1_DIM], bd2;

    TransformerModel() : blocks{AttentionBlock(1), AttentionBlock(1000)} {
        int s = 5000;
        for (int k = 0; k < DENSE1_DIM; k++) {
            Wd1[k] = placeholder_w(s++); bd1[k] = placeholder_w(s++);
            Wd2[k] = placeholder_w(s++);
        }
        bd2 = placeholder_w(s++);
    }

    double infer(fixed_t x_in[WINDOW]) const {
        fixed_t buf1[WINDOW], buf2[WINDOW];
        for (int t = 0; t < WINDOW; t++) buf1[t] = x_in[t];

        blocks[0].apply(buf1, buf2);
        blocks[1].apply(buf2, buf1);

        // GlobalAveragePooling1D
        int64_t sum = 0;
        for (int t = 0; t < WINDOW; t++) sum += buf1[t];
        fixed_t avg = static_cast<fixed_t>(sum / WINDOW);

        // Dense(32) relu
        fixed_t d1[DENSE1_DIM];
        for (int k = 0; k < DENSE1_DIM; k++)
            d1[k] = relu(fmul(avg, Wd1[k]) + bd1[k]);

        // Dense(1)
        fixed_t y = bd2;
        for (int k = 0; k < DENSE1_DIM; k++)
            y += fmul(d1[k], Wd2[k]);

        return to_double(y);
    }
};

int main() {
    TransformerModel model;
    fixed_t x_in[WINDOW];
    for (int t = 0; t < WINDOW; t++)
        x_in[t] = to_fixed(0.9 - 0.01 * t);

    const int N = 100;
    std::vector<double> latences_us;
    latences_us.reserve(N);
    double dernier_resultat = 0.0;

    for (int run = 0; run < N; run++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        dernier_resultat = model.infer(x_in);
        auto t1 = std::chrono::high_resolution_clock::now();
        latences_us.push_back(
            std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    double somme = 0.0, maxv = 0.0;
    for (double v : latences_us) { somme += v; if (v > maxv) maxv = v; }
    double moyenne = somme / N;
    double variance = 0.0;
    for (double v : latences_us) variance += (v - moyenne) * (v - moyenne);
    double ecart_type = std::sqrt(variance / N);

    std::cout << "=== Mesure de latence Transformer Encodeur (N=" << N << ") ===\n";
    std::cout << "Prediction (derniere) = " << dernier_resultat << "\n";
    std::cout << "Latence moyenne (us)  = " << moyenne << "\n";
    std::cout << "Latence max (us)      = " << maxv << "\n";
    std::cout << "Ecart-type (us)       = " << ecart_type << "\n";
    return 0;
}
