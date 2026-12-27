package net.daveray.ddqn.net;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Random;

/**
 * Factorized Gaussian Noisy Linear Layer (Fortunato et al., 2018).
 * Parameterizes weights as w = mu_w + sigma_w * eps_w and biases as b = mu_b + sigma_b * eps_b
 * using factorized Gaussian noise eps_w = f(eps_in) * f(eps_out), where f(x) = sgn(x) * sqrt(|x|).
 * Tracks per-parameter Adam first/second moments for mu and sigma matrices independently.
 */
public class NoisyDenseLayer {

    public final int inputDim;
    public final int outputDim;
    private final double sigmaInit;

    // Learnable mean (mu) and noise-scale (sigma) parameters
    public final double[][] muWeights;
    public final double[][] sigmaWeights;
    public final double[] muBiases;
    public final double[] sigmaBiases;

    // Adam first (m) and second (v) moment buffers
    public final double[][] mMuWeights;
    public final double[][] vMuWeights;
    public final double[][] mSigmaWeights;
    public final double[][] vSigmaWeights;

    public final double[] mMuBiases;
    public final double[] vMuBiases;
    public final double[] mSigmaBiases;
    public final double[] vSigmaBiases;

    // Cached factorized noise vectors and effective sampled weights for backprop
    private final double[] epsIn;
    private final double[] epsOut;
    private final double[][] effectiveWeights;
    private final double[] effectiveBiases;

    public NoisyDenseLayer(int inputDim, int outputDim, Random rand) {
        this(inputDim, outputDim, 0.5, rand);
    }

    public NoisyDenseLayer(int inputDim, int outputDim, double sigmaInit, Random rand) {
        this.inputDim = inputDim;
        this.outputDim = outputDim;
        this.sigmaInit = sigmaInit;

        this.muWeights = new double[inputDim][outputDim];
        this.sigmaWeights = new double[inputDim][outputDim];
        this.muBiases = new double[outputDim];
        this.sigmaBiases = new double[outputDim];

        this.mMuWeights = new double[inputDim][outputDim];
        this.vMuWeights = new double[inputDim][outputDim];
        this.mSigmaWeights = new double[inputDim][outputDim];
        this.vSigmaWeights = new double[inputDim][outputDim];

        this.mMuBiases = new double[outputDim];
        this.vMuBiases = new double[outputDim];
        this.mSigmaBiases = new double[outputDim];
        this.vSigmaBiases = new double[outputDim];

        this.epsIn = new double[inputDim];
        this.epsOut = new double[outputDim];
        this.effectiveWeights = new double[inputDim][outputDim];
        this.effectiveBiases = new double[outputDim];

        // Fortunato et al. Section 3.2 initialization:
        // mu ~ Uniform[-1 / sqrt(p), +1 / sqrt(p)], sigma = sigma_0 / sqrt(p)
        double muBound = 1.0 / Math.sqrt(inputDim);
        double sigmaVal = sigmaInit / Math.sqrt(inputDim);

        for (int i = 0; i < inputDim; i++) {
            for (int j = 0; j < outputDim; j++) {
                muWeights[i][j] = (rand.nextDouble() * 2.0 - 1.0) * muBound;
                sigmaWeights[i][j] = sigmaVal;
            }
        }
        for (int j = 0; j < outputDim; j++) {
            muBiases[j] = (rand.nextDouble() * 2.0 - 1.0) * muBound;
            sigmaBiases[j] = sigmaVal;
        }

        resetNoise(rand);
    }

    /**
     * Resamples factorized Gaussian noise vectors epsIn and epsOut and refreshes effective weights.
     */
    public void resetNoise(Random rand) {
        for (int i = 0; i < inputDim; i++) {
            epsIn[i] = factorizedTransform(rand.nextGaussian());
        }
        for (int j = 0; j < outputDim; j++) {
            epsOut[j] = factorizedTransform(rand.nextGaussian());
        }
        refreshEffectiveParameters();
    }

    /**
     * Sets noise vectors to zero so forward passes are strictly deterministic during evaluation/live mode.
     */
    public void clearNoise() {
        java.util.Arrays.fill(epsIn, 0.0);
        java.util.Arrays.fill(epsOut, 0.0);
        refreshEffectiveParameters();
    }

    private static double factorizedTransform(double x) {
        return Math.signum(x) * Math.sqrt(Math.abs(x));
    }

    private void refreshEffectiveParameters() {
        for (int i = 0; i < inputDim; i++) {
            double ei = epsIn[i];
            for (int j = 0; j < outputDim; j++) {
                effectiveWeights[i][j] = muWeights[i][j] + sigmaWeights[i][j] * (ei * epsOut[j]);
            }
        }
        for (int j = 0; j < outputDim; j++) {
            effectiveBiases[j] = muBiases[j] + sigmaBiases[j] * epsOut[j];
        }
    }

    /**
     * Forward pass using either active sampled noise (training) or deterministic mu parameters (eval/live).
     */
    public double[] forward(double[] input, boolean deterministic) {
        double[] out = new double[outputDim];
        if (deterministic) {
            for (int j = 0; j < outputDim; j++) {
                double sum = muBiases[j];
                for (int i = 0; i < inputDim; i++) {
                    sum += input[i] * muWeights[i][j];
                }
                out[j] = sum;
            }
        } else {
            for (int j = 0; j < outputDim; j++) {
                double sum = effectiveBiases[j];
                for (int i = 0; i < inputDim; i++) {
                    sum += input[i] * effectiveWeights[i][j];
                }
                out[j] = sum;
            }
        }
        return out;
    }

    /**
     * Computes input gradient dInput without mutating weights (used prior to global gradient norm clipping).
     */
    public double[] backpropInputOnly(double[] dOut, boolean deterministic) {
        double[] dIn = new double[inputDim];
        double[][] activeW = deterministic ? muWeights : effectiveWeights;
        for (int i = 0; i < inputDim; i++) {
            double err = 0.0;
            for (int j = 0; j < outputDim; j++) {
                err += dOut[j] * activeW[i][j];
            }
            dIn[i] = err;
        }
        return dIn;
    }

    /**
     * Computes squared L2 norm of all parameter gradients (muWeights, sigmaWeights, muBiases, sigmaBiases)
     * for global gradient clipping prior to Adam updates.
     */
    public double computeGradNormSq(double[] input, double[] dOut) {
        double sumSq = 0.0;
        for (int j = 0; j < outputDim; j++) {
            double gB = dOut[j];
            double gSigmaB = gB * epsOut[j];
            sumSq += (gB * gB) + (gSigmaB * gSigmaB);
        }
        for (int i = 0; i < inputDim; i++) {
            double inVal = input[i];
            double ei = epsIn[i];
            for (int j = 0; j < outputDim; j++) {
                double gMuW = dOut[j] * inVal;
                double gSigmaW = gMuW * (ei * epsOut[j]);
                sumSq += (gMuW * gMuW) + (gSigmaW * gSigmaW);
            }
        }
        return sumSq;
    }

    /**
     * Backpropagates output gradients dOut, updates mu and sigma parameters via Adam,
     * refreshes effective weights, and returns dInput.
     */
    public double[] backwardAndUpdateAdam(double[] input, double[] dOut,
                                          double effectiveLr, double beta1, double beta2,
                                          double biasCorrection1, double biasCorrection2, double eps) {
        double[] dInput = new double[inputDim];

        for (int i = 0; i < inputDim; i++) {
            double error = 0.0;
            double inVal = input[i];
            double ei = epsIn[i];

            for (int j = 0; j < outputDim; j++) {
                double dJ = dOut[j];
                double noiseFactor = ei * epsOut[j];

                // Gradient with respect to input uses the active forward weight
                error += dJ * effectiveWeights[i][j];

                // Update muWeights[i][j]
                double gradMuW = dJ * inVal;
                mMuWeights[i][j] = beta1 * mMuWeights[i][j] + (1.0 - beta1) * gradMuW;
                vMuWeights[i][j] = beta2 * vMuWeights[i][j] + (1.0 - beta2) * (gradMuW * gradMuW);
                double mHatMu = mMuWeights[i][j] / biasCorrection1;
                double vHatMu = vMuWeights[i][j] / biasCorrection2;
                muWeights[i][j] -= effectiveLr * mHatMu / (Math.sqrt(vHatMu) + eps);

                // Update sigmaWeights[i][j]
                double gradSigmaW = gradMuW * noiseFactor;
                mSigmaWeights[i][j] = beta1 * mSigmaWeights[i][j] + (1.0 - beta1) * gradSigmaW;
                vSigmaWeights[i][j] = beta2 * vSigmaWeights[i][j] + (1.0 - beta2) * (gradSigmaW * gradSigmaW);
                double mHatSig = mSigmaWeights[i][j] / biasCorrection1;
                double vHatSig = vSigmaWeights[i][j] / biasCorrection2;
                sigmaWeights[i][j] -= effectiveLr * mHatSig / (Math.sqrt(vHatSig) + eps);
            }
            dInput[i] = error;
        }

        for (int j = 0; j < outputDim; j++) {
            double gradMuB = dOut[j];
            mMuBiases[j] = beta1 * mMuBiases[j] + (1.0 - beta1) * gradMuB;
            vMuBiases[j] = beta2 * vMuBiases[j] + (1.0 - beta2) * (gradMuB * gradMuB);
            double mHatMuB = mMuBiases[j] / biasCorrection1;
            double vHatMuB = vMuBiases[j] / biasCorrection2;
            muBiases[j] -= effectiveLr * mHatMuB / (Math.sqrt(vHatMuB) + eps);

            double gradSigmaB = gradMuB * epsOut[j];
            mSigmaBiases[j] = beta1 * mSigmaBiases[j] + (1.0 - beta1) * gradSigmaB;
            vSigmaBiases[j] = beta2 * vSigmaBiases[j] + (1.0 - beta2) * (gradSigmaB * gradSigmaB);
            double mHatSigB = mSigmaBiases[j] / biasCorrection1;
            double vHatSigB = vSigmaBiases[j] / biasCorrection2;
            sigmaBiases[j] -= effectiveLr * mHatSigB / (Math.sqrt(vHatSigB) + eps);
        }

        refreshEffectiveParameters();
        return dInput;
    }

    public void copyFrom(NoisyDenseLayer source) {
        for (int i = 0; i < inputDim; i++) {
            System.arraycopy(source.muWeights[i], 0, this.muWeights[i], 0, outputDim);
            System.arraycopy(source.sigmaWeights[i], 0, this.sigmaWeights[i], 0, outputDim);
        }
        System.arraycopy(source.muBiases, 0, this.muBiases, 0, outputDim);
        System.arraycopy(source.sigmaBiases, 0, this.sigmaBiases, 0, outputDim);
        System.arraycopy(source.epsIn, 0, this.epsIn, 0, inputDim);
        System.arraycopy(source.epsOut, 0, this.epsOut, 0, outputDim);
        refreshEffectiveParameters();
    }

    public void save(DataOutputStream dos) throws IOException {
        for (int i = 0; i < inputDim; i++) {
            for (int j = 0; j < outputDim; j++) {
                dos.writeDouble(muWeights[i][j]);
                dos.writeDouble(mMuWeights[i][j]);
                dos.writeDouble(vMuWeights[i][j]);
                dos.writeDouble(sigmaWeights[i][j]);
                dos.writeDouble(mSigmaWeights[i][j]);
                dos.writeDouble(vSigmaWeights[i][j]);
            }
        }
        for (int j = 0; j < outputDim; j++) {
            dos.writeDouble(muBiases[j]);
            dos.writeDouble(mMuBiases[j]);
            dos.writeDouble(vMuBiases[j]);
            dos.writeDouble(sigmaBiases[j]);
            dos.writeDouble(mSigmaBiases[j]);
            dos.writeDouble(vSigmaBiases[j]);
        }
    }

    public void load(DataInputStream dis) throws IOException {
        for (int i = 0; i < inputDim; i++) {
            for (int j = 0; j < outputDim; j++) {
                muWeights[i][j] = dis.readDouble();
                mMuWeights[i][j] = dis.readDouble();
                vMuWeights[i][j] = dis.readDouble();
                sigmaWeights[i][j] = dis.readDouble();
                mSigmaWeights[i][j] = dis.readDouble();
                vSigmaWeights[i][j] = dis.readDouble();
            }
        }
        for (int j = 0; j < outputDim; j++) {
            muBiases[j] = dis.readDouble();
            mMuBiases[j] = dis.readDouble();
            vMuBiases[j] = dis.readDouble();
            sigmaBiases[j] = dis.readDouble();
            mSigmaBiases[j] = dis.readDouble();
            vSigmaBiases[j] = dis.readDouble();
        }
        clearNoise();
    }

    /**
     * Diagnostic summary of mean absolute sigma noise scale across weights.
     */
    public double meanAbsSigmaWeight() {
        double sum = 0.0;
        int count = inputDim * outputDim;
        for (int i = 0; i < inputDim; i++) {
            for (int j = 0; j < outputDim; j++) {
                sum += Math.abs(sigmaWeights[i][j]);
            }
        }
        return count > 0 ? (sum / count) : 0.0;
    }

    // Package-private noise buffer accessors for IQNQuantileHelper
    double[] epsIn() { return epsIn; }
    double[] epsOut() { return epsOut; }
    double[][] effectiveWeights() { return effectiveWeights; }
}
