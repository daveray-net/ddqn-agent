package net.daveray.ddqn.net;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Random;

/**
 * Dense (Linear) Layer with He initialization and per-parameter Adam moment tracking.
 */
public class DenseLayer {
    public final double[][] weights; // [inputDim][outputDim]
    public final double[] biases;    // [outputDim]
    public final int inputDim;
    public final int outputDim;

    // Adam state tracking matrices
    public final double[][] mWeights;
    public final double[][] vWeights;
    public final double[] mBiases;
    public final double[] vBiases;

    public DenseLayer(int inputDim, int outputDim, Random rand) {
        this.inputDim = inputDim;
        this.outputDim = outputDim;
        this.weights = new double[inputDim][outputDim];
        this.biases = new double[outputDim];

        this.mWeights = new double[inputDim][outputDim];
        this.vWeights = new double[inputDim][outputDim];
        this.mBiases = new double[outputDim];
        this.vBiases = new double[outputDim];

        // He Initialization
        double stdDev = Math.sqrt(2.0 / inputDim);
        for (int i = 0; i < inputDim; i++) {
            for (int j = 0; j < outputDim; j++) {
                weights[i][j] = rand.nextGaussian() * stdDev;
            }
        }
    }

    public double[] forward(double[] input) {
        double[] out = new double[outputDim];
        for (int j = 0; j < outputDim; j++) {
            double sum = biases[j];
            for (int i = 0; i < inputDim; i++) {
                sum += input[i] * weights[i][j];
            }
            out[j] = sum;
        }
        return out;
    }

    /**
     * Backpropagates output gradients dOut through this layer, updates weights/biases
     * via Adam, and returns the input gradient vector dInput.
     */
    public double[] backwardAndUpdateAdam(double[] input, double[] dOut,
                                          double effectiveLr, double beta1, double beta2,
                                          double biasCorrection1, double biasCorrection2, double eps) {
        double[] dInput = new double[inputDim];

        for (int i = 0; i < inputDim; i++) {
            double error = 0.0;
            double inVal = input[i];
            for (int j = 0; j < outputDim; j++) {
                double gradW = dOut[j] * inVal;
                error += dOut[j] * weights[i][j];

                mWeights[i][j] = beta1 * mWeights[i][j] + (1.0 - beta1) * gradW;
                vWeights[i][j] = beta2 * vWeights[i][j] + (1.0 - beta2) * (gradW * gradW);

                double mHat = mWeights[i][j] / biasCorrection1;
                double vHat = vWeights[i][j] / biasCorrection2;

                weights[i][j] -= effectiveLr * mHat / (Math.sqrt(vHat) + eps);
            }
            dInput[i] = error;
        }

        for (int j = 0; j < outputDim; j++) {
            double gradB = dOut[j];
            mBiases[j] = beta1 * mBiases[j] + (1.0 - beta1) * gradB;
            vBiases[j] = beta2 * vBiases[j] + (1.0 - beta2) * (gradB * gradB);

            double mHatB = mBiases[j] / biasCorrection1;
            double vHatB = vBiases[j] / biasCorrection2;

            biases[j] -= effectiveLr * mHatB / (Math.sqrt(vHatB) + eps);
        }

        return dInput;
    }

    public void copyFrom(DenseLayer source) {
        for (int i = 0; i < inputDim; i++) {
            System.arraycopy(source.weights[i], 0, this.weights[i], 0, outputDim);
        }
        System.arraycopy(source.biases, 0, this.biases, 0, outputDim);
    }

    public void save(DataOutputStream dos) throws IOException {
        for (int i = 0; i < inputDim; i++) {
            for (int j = 0; j < outputDim; j++) {
                dos.writeDouble(weights[i][j]);
                dos.writeDouble(mWeights[i][j]);
                dos.writeDouble(vWeights[i][j]);
            }
        }
        for (int j = 0; j < outputDim; j++) {
            dos.writeDouble(biases[j]);
            dos.writeDouble(mBiases[j]);
            dos.writeDouble(vBiases[j]);
        }
    }

    public void load(DataInputStream dis) throws IOException {
        for (int i = 0; i < inputDim; i++) {
            for (int j = 0; j < outputDim; j++) {
                weights[i][j] = dis.readDouble();
                mWeights[i][j] = dis.readDouble();
                vWeights[i][j] = dis.readDouble();
            }
        }
        for (int j = 0; j < outputDim; j++) {
            biases[j] = dis.readDouble();
            mBiases[j] = dis.readDouble();
            vBiases[j] = dis.readDouble();
        }
    }
}
