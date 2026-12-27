package net.daveray.ddqn.net;

import java.util.Random;

/**
 * Isolated mathematical and gradient-accumulation helper for Implicit Quantile Networks (Dabney et al., 2018).
 * Keeps cosine basis expansion, Hadamard state-quantile fusion, pairwise Quantile Huber loss,
 * and multi-quantile gradient accumulation cleanly decoupled from NoisyDenseLayer and NoisyDuelingQNetwork.
 */
public final class IQNQuantileHelper {

    public static final int COSINE_EMBED_DIM = 64;
    public static final double HUBER_KAPPA = 1.0;

    private IQNQuantileHelper() {}

    /**
     * Per-layer gradient accumulator for NoisyDenseLayer across N sampled quantiles.
     */
    public static final class NoisyGradAccumulator {
        private final NoisyDenseLayer layer;
        public final double[][] gradMuW;
        public final double[][] gradSigmaW;
        public final double[] gradMuB;
        public final double[] gradSigmaB;

        public NoisyGradAccumulator(NoisyDenseLayer layer) {
            this.layer = layer;
            this.gradMuW = new double[layer.inputDim][layer.outputDim];
            this.gradSigmaW = new double[layer.inputDim][layer.outputDim];
            this.gradMuB = new double[layer.outputDim];
            this.gradSigmaB = new double[layer.outputDim];
        }

        public double[] accumulate(double[] input, double[] dOut, boolean deterministic) {
            return accumulateNoisyGradients(layer, input, dOut, this, deterministic);
        }

        public double gradNormSq() {
            return normSq();
        }

        public double normSq() {
            double sumSq = 0.0;
            for (int j = 0; j < gradMuB.length; j++) {
                sumSq += gradMuB[j] * gradMuB[j] + gradSigmaB[j] * gradSigmaB[j];
            }
            for (int i = 0; i < gradMuW.length; i++) {
                for (int j = 0; j < gradMuW[i].length; j++) {
                    sumSq += gradMuW[i][j] * gradMuW[i][j] + gradSigmaW[i][j] * gradSigmaW[i][j];
                }
            }
            return sumSq;
        }

        public void scale(double factor) {
            for (int j = 0; j < gradMuB.length; j++) {
                gradMuB[j] *= factor;
                gradSigmaB[j] *= factor;
            }
            for (int i = 0; i < gradMuW.length; i++) {
                for (int j = 0; j < gradMuW[i].length; j++) {
                    gradMuW[i][j] *= factor;
                    gradSigmaW[i][j] *= factor;
                }
            }
        }

        public void applyAdam(double effectiveLr, double beta1, double beta2,
                              double biasCorrection1, double biasCorrection2, double eps) {
            applyNoisyAdam(layer, this, effectiveLr, beta1, beta2, biasCorrection1, biasCorrection2, eps);
        }
    }

    /**
     * Per-layer gradient accumulator for DenseLayer across N sampled quantiles.
     */
    public static final class DenseGradAccumulator {
        private final DenseLayer layer;
        public final double[][] gradW;
        public final double[] gradB;

        public DenseGradAccumulator(DenseLayer layer) {
            this.layer = layer;
            this.gradW = new double[layer.inputDim][layer.outputDim];
            this.gradB = new double[layer.outputDim];
        }

        public void accumulate(double[] input, double[] dOut) {
            accumulateDenseGradients(layer, input, dOut, this);
        }

        public double gradNormSq() {
            return normSq();
        }

        public double normSq() {
            double sumSq = 0.0;
            for (double b : gradB) sumSq += b * b;
            for (double[] row : gradW) {
                for (double w : row) sumSq += w * w;
            }
            return sumSq;
        }

        public void scale(double factor) {
            for (int j = 0; j < gradB.length; j++) gradB[j] *= factor;
            for (double[] row : gradW) {
                for (int j = 0; j < row.length; j++) row[j] *= factor;
            }
        }

        public void applyAdam(double effectiveLr, double beta1, double beta2,
                              double biasCorrection1, double biasCorrection2, double eps) {
            applyDenseAdam(layer, this, effectiveLr, beta1, beta2, biasCorrection1, biasCorrection2, eps);
        }
    }

    /**
     * Samples N uniform quantile fractions tau_i ~ U([0, 1]).
     */
    public static double[] sampleQuantiles(int count, Random rand) {
        double[] taus = new double[count];
        for (int i = 0; i < count; i++) {
            taus[i] = rand.nextDouble();
        }
        return taus;
    }

    /**
     * Computes the n-dimensional cosine basis expansion phi_j(tau) = cos(pi * j * tau) for j = 1..COSINE_EMBED_DIM.
     */
    public static double[] cosineBasis(double tau) {
        return computeCosineBasis(tau, COSINE_EMBED_DIM);
    }

    /**
     * Computes a cosine basis expansion phi_j(tau) = cos(pi * j * tau) for j = 1..embedDim.
     */
    public static double[] computeCosineBasis(double tau, int embedDim) {
        double[] basis = new double[embedDim];
        for (int j = 0; j < embedDim; j++) {
            basis[j] = Math.cos(Math.PI * (j + 1) * tau);
        }
        return basis;
    }

    /**
     * Element-wise Hadamard product: h(s, tau) = psi(s) (*) phi(tau).
     */
    public static double[] hadamardProduct(double[] stateFeatures, double[] quantileEmbedding) {
        double[] fused = new double[stateFeatures.length];
        for (int d = 0; d < fused.length; d++) {
            fused[d] = stateFeatures[d] * quantileEmbedding[d];
        }
        return fused;
    }

    /**
     * Alias for hadamardProduct used by RainbowIQNNetwork.
     */
    public static double[] hadamardFuse(double[] stateFeatures, double[] quantileEmbedding) {
        return hadamardProduct(stateFeatures, quantileEmbedding);
    }

    /**
     * Computes squared L2 gradient norm for a deterministic DenseLayer input/output gradient pair.
     */
    public static double denseInputGradNormSq(double[] input, double[] dOut) {
        double sumSq = 0.0;
        for (double gB : dOut) {
            sumSq += gB * gB;
        }
        for (double inVal : input) {
            double inSq = inVal * inVal;
            for (double gB : dOut) {
                sumSq += inSq * (gB * gB);
            }
        }
        return sumSq;
    }

    /**
     * Computes pairwise Quantile Huber loss gradients wrt online quantile predictions Z_online(s, a; tau_i)
     * and returns the mean absolute pairwise TD error for Prioritized Experience Replay updates.
     */
    public static double computeQuantileHuberGradients(double[] onlineValues, double[] targetValues,
                                                       double[] taus, double[] dOnlineOut) {
        int nOnline = onlineValues.length;
        int nTarget = targetValues.length;
        double invN = 1.0 / nOnline;
        double totalAbsTd = 0.0;

        for (int i = 0; i < nOnline; i++) {
            double gradSum = 0.0;
            for (int j = 0; j < nTarget; j++) {
                // Pairwise TD error: delta_{i,j} = target_j - online_i
                double delta = targetValues[j] - onlineValues[i];
                totalAbsTd += Math.abs(delta);

                // Derivative of Huber loss L_kappa(delta) wrt online_i = -dL_kappa/ddelta
                double dHuberDOnline = (Math.abs(delta) <= HUBER_KAPPA)
                        ? -delta
                        : (-HUBER_KAPPA * Math.signum(delta));

                // Asymmetric quantile weight |tau_i - I(delta < 0)|
                double quantileWeight = Math.abs(taus[i] - (delta < 0.0 ? 1.0 : 0.0));
                gradSum += quantileWeight * dHuberDOnline;
            }
            dOnlineOut[i] = gradSum * invN;
        }

        return totalAbsTd / ((double) nOnline * nTarget);
    }

    /**
     * Alias for computeQuantileHuberGradients used by RainbowIQNNetwork.
     */
    public static double computePairwiseHuberGradients(double[] onlineValues, double[] targetValues,
                                                       double[] taus, double[] dOnlineOut) {
        return computeQuantileHuberGradients(onlineValues, targetValues, taus, dOnlineOut);
    }

    /**
     * Accumulates mu and sigma gradients for a NoisyDenseLayer across quantile samples
     * and returns dInput using the layer's current sampled weights.
     */
    public static double[] accumulateNoisyGradients(NoisyDenseLayer layer, double[] input, double[] dOut,
                                                      NoisyGradAccumulator acc) {
        return accumulateNoisyGradients(layer, input, dOut, acc, false);
    }

    /**
     * Accumulates mu and sigma gradients for a NoisyDenseLayer across quantile samples
     * with deterministic flag support and returns dInput.
     */
    public static double[] accumulateNoisyGradients(NoisyDenseLayer layer, double[] input, double[] dOut,
                                                      NoisyGradAccumulator acc, boolean deterministic) {
        double[] dInput = new double[layer.inputDim];
        double[] epsIn = layer.epsIn();
        double[] epsOut = layer.epsOut();
        double[][] activeW = deterministic ? layer.muWeights : layer.effectiveWeights();

        for (int i = 0; i < layer.inputDim; i++) {
            double err = 0.0;
            double inVal = input[i];
            double ei = epsIn[i];
            for (int j = 0; j < layer.outputDim; j++) {
                double dJ = dOut[j];
                err += dJ * activeW[i][j];

                double gMuW = dJ * inVal;
                acc.gradMuW[i][j] += gMuW;
                if (!deterministic) {
                    acc.gradSigmaW[i][j] += gMuW * (ei * epsOut[j]);
                }
            }
            dInput[i] = err;
        }

        for (int j = 0; j < layer.outputDim; j++) {
            double dJ = dOut[j];
            acc.gradMuB[j] += dJ;
            if (!deterministic) {
                acc.gradSigmaB[j] += dJ * epsOut[j];
            }
        }

        return dInput;
    }

    /**
     * Accumulates weight and bias gradients for a deterministic DenseLayer across quantile samples.
     */
    public static void accumulateDenseGradients(DenseLayer layer, double[] input, double[] dOut,
                                                DenseGradAccumulator acc) {
        for (int i = 0; i < layer.inputDim; i++) {
            double inVal = input[i];
            for (int j = 0; j < layer.outputDim; j++) {
                acc.gradW[i][j] += dOut[j] * inVal;
            }
        }
        for (int j = 0; j < layer.outputDim; j++) {
            acc.gradB[j] += dOut[j];
        }
    }

    /**
     * Applies one Adam optimizer step to a NoisyDenseLayer from its accumulated gradients.
     */
    public static void applyNoisyAdam(NoisyDenseLayer layer, NoisyGradAccumulator acc,
                                      double effectiveLr, double beta1, double beta2,
                                      double biasCorrection1, double biasCorrection2, double eps) {
        for (int i = 0; i < layer.inputDim; i++) {
            for (int j = 0; j < layer.outputDim; j++) {
                double gMu = acc.gradMuW[i][j];
                layer.mMuWeights[i][j] = beta1 * layer.mMuWeights[i][j] + (1.0 - beta1) * gMu;
                layer.vMuWeights[i][j] = beta2 * layer.vMuWeights[i][j] + (1.0 - beta2) * (gMu * gMu);
                layer.muWeights[i][j] -= effectiveLr * (layer.mMuWeights[i][j] / biasCorrection1)
                        / (Math.sqrt(layer.vMuWeights[i][j] / biasCorrection2) + eps);

                double gSig = acc.gradSigmaW[i][j];
                layer.mSigmaWeights[i][j] = beta1 * layer.mSigmaWeights[i][j] + (1.0 - beta1) * gSig;
                layer.vSigmaWeights[i][j] = beta2 * layer.vSigmaWeights[i][j] + (1.0 - beta2) * (gSig * gSig);
                layer.sigmaWeights[i][j] -= effectiveLr * (layer.mSigmaWeights[i][j] / biasCorrection1)
                        / (Math.sqrt(layer.vSigmaWeights[i][j] / biasCorrection2) + eps);
            }
        }

        for (int j = 0; j < layer.outputDim; j++) {
            double gMuB = acc.gradMuB[j];
            layer.mMuBiases[j] = beta1 * layer.mMuBiases[j] + (1.0 - beta1) * gMuB;
            layer.vMuBiases[j] = beta2 * layer.vMuBiases[j] + (1.0 - beta2) * (gMuB * gMuB);
            layer.muBiases[j] -= effectiveLr * (layer.mMuBiases[j] / biasCorrection1)
                    / (Math.sqrt(layer.vMuBiases[j] / biasCorrection2) + eps);

            double gSigB = acc.gradSigmaB[j];
            layer.mSigmaBiases[j] = beta1 * layer.mSigmaBiases[j] + (1.0 - beta1) * gSigB;
            layer.vSigmaBiases[j] = beta2 * layer.vSigmaBiases[j] + (1.0 - beta2) * (gSigB * gSigB);
            layer.sigmaBiases[j] -= effectiveLr * (layer.mSigmaBiases[j] / biasCorrection1)
                    / (Math.sqrt(layer.vSigmaBiases[j] / biasCorrection2) + eps);
        }
    }

    /**
     * Applies one Adam optimizer step to a DenseLayer from its accumulated gradients.
     */
    public static void applyDenseAdam(DenseLayer layer, DenseGradAccumulator acc,
                                      double effectiveLr, double beta1, double beta2,
                                      double biasCorrection1, double biasCorrection2, double eps) {
        for (int i = 0; i < layer.inputDim; i++) {
            for (int j = 0; j < layer.outputDim; j++) {
                double g = acc.gradW[i][j];
                layer.mWeights[i][j] = beta1 * layer.mWeights[i][j] + (1.0 - beta1) * g;
                layer.vWeights[i][j] = beta2 * layer.vWeights[i][j] + (1.0 - beta2) * (g * g);
                layer.weights[i][j] -= effectiveLr * (layer.mWeights[i][j] / biasCorrection1)
                        / (Math.sqrt(layer.vWeights[i][j] / biasCorrection2) + eps);
            }
        }
        for (int j = 0; j < layer.outputDim; j++) {
            double gB = acc.gradB[j];
            layer.mBiases[j] = beta1 * layer.mBiases[j] + (1.0 - beta1) * gB;
            layer.vBiases[j] = beta2 * layer.vBiases[j] + (1.0 - beta2) * (gB * gB);
            layer.biases[j] -= effectiveLr * (layer.mBiases[j] / biasCorrection1)
                    / (Math.sqrt(layer.vBiases[j] / biasCorrection2) + eps);
        }
    }
}
