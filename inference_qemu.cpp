// Programme de mesure de latence d'inference LSTM sur ARM64 (Cortex-A53) sous QEMU.
// Reprend exactement la logique numerique de lstm_inference.cpp (Annexe B),
// en C++ standard (sans ap_fixed/hls::stream, non disponibles hors Vivado HLS),
// pour permettre une compilation croisee et une execution sous emulation QEMU.
// L'objectif est de mesurer un temps d'execution reel (Phase 4), remplacant
// les valeurs precedemment presentees comme estimees.

#include <iostream>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

#define WINDOW_SIZE 30
#define LSTM1_UNITS 64
#define LSTM2_UNITS 32

// Quantification INT8 simulee (memes principes que Eq. II.9 du memoire)
// mais calcul effectue en virgule fixe 16 bits (equivalent ap_fixed<16,4>)
// via un entier 32 bits mis a l'echelle (scale = 2^12), pour rester
// portable en C++ standard hors HLS.
typedef int32_t fixed_t;
constexpr int FRAC_BITS = 12;
constexpr int32_t SCALE = 1 << FRAC_BITS;

inline fixed_t to_fixed(double x) {
    return static_cast<fixed_t>(x * SCALE);
}
inline double to_double(fixed_t x) {
    return static_cast<double>(x) / SCALE;
}
inline fixed_t fmul(fixed_t a, fixed_t b) {
    return static_cast<fixed_t>((static_cast<int64_t>(a) * b) >> FRAC_BITS);
}

inline fixed_t sigmoid_approx(fixed_t x) {
    double xd = to_double(x);
    if (xd < -4.0) return to_fixed(0.0);
    if (xd >  4.0) return to_fixed(1.0);
    return to_fixed(0.5) + fmul(x, to_fixed(0.125));
}

inline fixed_t tanh_approx(fixed_t x) {
    double xd = to_double(x);
    if (xd < -2.0) return to_fixed(-1.0);
    if (xd >  2.0) return to_fixed(1.0);
    return fmul(x, to_fixed(0.5));
}

static const fixed_t W_f1  = to_fixed(0.12);
static const fixed_t b_f1  = to_fixed(0.01);
static const fixed_t W_dense_val = to_fixed(0.03);
static const fixed_t b_dense = to_fixed(0.50);

void lstm_cell_1(fixed_t x, fixed_t h_prev[LSTM1_UNITS], fixed_t c_prev[LSTM1_UNITS],
                  fixed_t h_new[LSTM1_UNITS], fixed_t c_new[LSTM1_UNITS]) {
    for (int u = 0; u < LSTM1_UNITS; u++) {
        fixed_t z = fmul(W_f1, x) + b_f1;
        fixed_t f = sigmoid_approx(z);
        fixed_t i = sigmoid_approx(z + to_fixed(0.1));
        fixed_t g = tanh_approx(z);
        fixed_t o = sigmoid_approx(z - to_fixed(0.1));
        c_new[u] = fmul(f, c_prev[u]) + fmul(i, g);
        h_new[u] = fmul(o, tanh_approx(c_new[u]));
    }
}

void lstm_cell_2(fixed_t x_in[LSTM1_UNITS], fixed_t h_prev[LSTM2_UNITS], fixed_t c_prev[LSTM2_UNITS],
                  fixed_t h_new[LSTM2_UNITS], fixed_t c_new[LSTM2_UNITS]) {
    for (int u = 0; u < LSTM2_UNITS; u++) {
        fixed_t wx = fmul(x_in[(u * 2) % LSTM1_UNITS], to_fixed(0.05));
        fixed_t z  = wx + fmul(h_prev[u], to_fixed(0.04));
        fixed_t f  = sigmoid_approx(z);
        fixed_t i  = sigmoid_approx(z + to_fixed(0.1));
        fixed_t g  = tanh_approx(z);
        fixed_t o  = sigmoid_approx(z - to_fixed(0.1));
        c_new[u]   = fmul(f, c_prev[u]) + fmul(i, g);
        h_new[u]   = fmul(o, tanh_approx(c_new[u]));
    }
}

fixed_t dense_output(fixed_t h[LSTM2_UNITS]) {
    fixed_t y = b_dense;
    for (int u = 0; u < LSTM2_UNITS; u++) {
        y += fmul(W_dense_val, h[u]);
    }
    return y;
}

double run_one_inference() {
    fixed_t h1[LSTM1_UNITS] = {0}, c1[LSTM1_UNITS] = {0};
    fixed_t h2[LSTM2_UNITS] = {0}, c2[LSTM2_UNITS] = {0};
    fixed_t h1n[LSTM1_UNITS], c1n[LSTM1_UNITS];
    fixed_t h2n[LSTM2_UNITS], c2n[LSTM2_UNITS];

    for (int t = 0; t < WINDOW_SIZE; t++) {
        double valeur_test = 0.9 - 0.01 * t;
        fixed_t x = to_fixed(valeur_test);
        lstm_cell_1(x, h1, c1, h1n, c1n);
        lstm_cell_2(h1n, h2, c2, h2n, c2n);
        for (int u = 0; u < LSTM1_UNITS; u++) { h1[u] = h1n[u]; c1[u] = c1n[u]; }
        for (int u = 0; u < LSTM2_UNITS; u++) { h2[u] = h2n[u]; c2[u] = c2n[u]; }
    }
    fixed_t result = dense_output(h2);
    return to_double(result);
}

int main() {
    const int N = 100; // meme N que la methodologie du memoire (section 2.4.3)
    std::vector<double> latences_us;
    latences_us.reserve(N);

    double dernier_resultat = 0.0;

    for (int run = 0; run < N; run++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        dernier_resultat = run_one_inference();
        auto t1 = std::chrono::high_resolution_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        latences_us.push_back(us);
    }

    double somme = 0.0, maxv = 0.0;
    for (double v : latences_us) { somme += v; if (v > maxv) maxv = v; }
    double moyenne = somme / N;

    double variance = 0.0;
    for (double v : latences_us) variance += (v - moyenne) * (v - moyenne);
    double ecart_type = std::sqrt(variance / N);

    std::cout << "=== Mesure de latence d'inference (N=" << N << ") ===\n";
    std::cout << "Prediction (derniere) = " << dernier_resultat << "\n";
    std::cout << "Latence moyenne (us)  = " << moyenne << "\n";
    std::cout << "Latence max (us)      = " << maxv << "\n";
    std::cout << "Ecart-type (us)       = " << ecart_type << "\n";
    return 0;
}
