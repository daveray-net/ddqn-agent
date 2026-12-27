package net.daveray.ddqn.net;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Random;

/**
 * Noisy Dueling Q-Network Architecture (Wang et al., 2016 + Fortunato et al., 2018).
 * Keeps the shared feature trunk deterministic (DenseLayer) while replacing the Value
 * and Advantage stream layers with Factorized NoisyDenseLayers for state-dependent exploration
 * and implicit weight regularization.
 */
public class NoisyDuelingQNetwork implements QNetwork {

    public record StreamDecomposition(double stateValue, double[] advantages, double[] qValues) {}

    private static final double INV_SQRT_2 = 1.0 / Math.sqrt(2.0);
    private static final double MAX_GRAD_NORM = 10.0;

    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.999;
    private static final double EPS = 1e-8;

    public final DenseLayer sharedFc1;        // stateDim -> hiddenDim (deterministic trunk)
    public final NoisyDenseLayer valueFc;     // hiddenDim -> streamDim
    public final NoisyDenseLayer valueOut;    // streamDim -> 1
    public final NoisyDenseLayer advFc;       // hiddenDim -> streamDim
    public final NoisyDenseLayer advOut;      // streamDim -> actionDim

    private final int actionDim;
    private int t = 0;
    private boolean evalMode = false;

    public NoisyDuelingQNetwork(int stateDim, int hiddenDim, int actionDim, Random rand) {
        this(stateDim, hiddenDim, actionDim, 0.5, rand);
    }

    public NoisyDuelingQNetwork(int stateDim, int hiddenDim, int actionDim, double sigmaInit, Random rand) {
        this.actionDim = actionDim;
        int streamDim = Math.max(16, hiddenDim / 2);

        this.sharedFc1 = new DenseLayer(stateDim, hiddenDim, rand);
        this.valueFc = new NoisyDenseLayer(hiddenDim, streamDim, sigmaInit, rand);
        this.valueOut = new NoisyDenseLayer(streamDim, 1, sigmaInit, rand);
        this.advFc = new NoisyDenseLayer(hiddenDim, streamDim, sigmaInit, rand);
        this.advOut = new NoisyDenseLayer(streamDim, actionDim, sigmaInit, rand);
    }

    @Override
    public NetworkArchitecture architecture() {
        return NetworkArchitecture.NOISY_DUELING;
    }

    @Override
    public void setEvalMode(boolean evalMode) {
        this.evalMode = evalMode;
        if (evalMode) {
            valueFc.clearNoise();
            valueOut.clearNoise();
            advFc.clearNoise();
            advOut.clearNoise();
        }
    }

    public boolean isEvalMode() {
        return this.evalMode;
    }

    @Override
    public void resetNoise(Random rand) {
        if (evalMode) {
            return;
        }
        valueFc.resetNoise(rand);
        valueOut.resetNoise(rand);
        advFc.resetNoise(rand);
        advOut.resetNoise(rand);
    }

    @Override
    public double[] predict(double[] state) {
        return evaluateStreams(state).qValues();
    }

    /**
     * Computes V(s), A(s, a), and aggregated Q(s, a) via Equation (9).
     * Uses deterministic mu parameters when evalMode is active, or sampled noisy parameters during training.
     */
    public StreamDecomposition evaluateStreams(double[] state) {
        double[] sharedAct = sharedFc1.forward(state);
        QNetwork.relu(sharedAct);

        // Value stream V(s)
        double[] vHid = valueFc.forward(sharedAct, evalMode);
        QNetwork.relu(vHid);
        double stateValue = valueOut.forward(vHid, evalMode)[0];

        // Advantage stream A(s, a)
        double[] aHid = advFc.forward(sharedAct, evalMode);
        QNetwork.relu(aHid);
        double[] advantages = advOut.forward(aHid, evalMode);

        // Equation (9): Q(s, a) = V(s) + (A(s, a) - mean_a'(A(s, a')))
        double meanAdv = 0.0;
        for (double a : advantages) {
            meanAdv += a;
        }
        meanAdv /= actionDim;

        double[] qValues = new double[actionDim];
        for (int a = 0; a < actionDim; a++) {
            qValues[a] = stateValue + (advantages[a] - meanAdv);
        }

        return new StreamDecomposition(stateValue, advantages, qValues);
    }

    @Override
    public void updateFrom(QNetwork source) {
        if (!(source instanceof NoisyDuelingQNetwork other)) {
            throw new IllegalArgumentException("Cannot copy weights from " + source.architecture() + " into NOISY_DUELING");
        }
        this.sharedFc1.copyFrom(other.sharedFc1);
        this.valueFc.copyFrom(other.valueFc);
        this.valueOut.copyFrom(other.valueOut);
        this.advFc.copyFrom(other.advFc);
        this.advOut.copyFrom(other.advOut);
    }

    @Override
    public void trainStep(double[] state, double[] targetQ, double lr, double isWeight) {
        t++;
        double effectiveLr = lr * isWeight;
        double biasCorrection1 = 1.0 - Math.pow(BETA1, t);
        double biasCorrection2 = 1.0 - Math.pow(BETA2, t);

        // 1. Forward Pass with Activation Caches (using current noisy parameters)
        double[] sharedRaw = sharedFc1.forward(state);
        double[] sharedAct = sharedRaw.clone();
        QNetwork.relu(sharedAct);

        double[] vHidRaw = valueFc.forward(sharedAct, false);
        double[] vHidAct = vHidRaw.clone();
        QNetwork.relu(vHidAct);
        double stateValue = valueOut.forward(vHidAct, false)[0];

        double[] aHidRaw = advFc.forward(sharedAct, false);
        double[] aHidAct = aHidRaw.clone();
        QNetwork.relu(aHidAct);
        double[] advantages = advOut.forward(aHidAct, false);

        double meanAdv = 0.0;
        for (double a : advantages) {
            meanAdv += a;
        }
        meanAdv /= actionDim;

        double[] predQ = new double[actionDim];
        for (int a = 0; a < actionDim; a++) {
            predQ[a] = stateValue + (advantages[a] - meanAdv);
        }

        // 2. Output Q Gradients (MSE derivative: pred - target)
        double[] dQ = new double[actionDim];
        double sumDQ = 0.0;
        for (int a = 0; a < actionDim; a++) {
            dQ[a] = predQ[a] - targetQ[a];
            sumDQ += dQ[a];
        }

        // 3. Exact Backward Pass Through Equation (9) Aggregation Module
        double[] dVOut = new double[]{sumDQ};
        double[] dAOut = new double[actionDim];
        for (int a = 0; a < actionDim; a++) {
            dAOut[a] = dQ[a] - (sumDQ / actionDim);
        }

        // 4. Pre-Update Activation Gradients for Shared Trunk Scaling (1 / sqrt(2))
        double[] dVHidAct = valueOut.backpropInputOnly(dVOut, false);
        double[] dVHidRaw = QNetwork.reluBackward(vHidRaw, dVHidAct);
        double[] dSharedFromV = valueFc.backpropInputOnly(dVHidRaw, false);

        double[] dAHidAct = advOut.backpropInputOnly(dAOut, false);
        double[] dAHidRaw = QNetwork.reluBackward(aHidRaw, dAHidAct);
        double[] dSharedFromA = advFc.backpropInputOnly(dAHidRaw, false);

        double[] dSharedAct = new double[sharedAct.length];
        for (int i = 0; i < dSharedAct.length; i++) {
            dSharedAct[i] = (dSharedFromV[i] + dSharedFromA[i]) * INV_SQRT_2;
        }
        double[] dSharedRaw = QNetwork.reluBackward(sharedRaw, dSharedAct);

        // 5. Global L2 Gradient Norm Clipping (<= 10.0) across deterministic + noisy parameters
        double gradNormSq = 0.0;
        gradNormSq += valueOut.computeGradNormSq(vHidAct, dVOut);
        gradNormSq += valueFc.computeGradNormSq(sharedAct, dVHidRaw);
        gradNormSq += advOut.computeGradNormSq(aHidAct, dAOut);
        gradNormSq += advFc.computeGradNormSq(sharedAct, dAHidRaw);
        gradNormSq += denseGradNormSq(state, dSharedRaw);

        double gradNorm = Math.sqrt(gradNormSq);
        double clipScale = (gradNorm > MAX_GRAD_NORM) ? (MAX_GRAD_NORM / gradNorm) : 1.0;

        if (clipScale < 1.0) {
            scaleArray(dVOut, clipScale);
            scaleArray(dVHidRaw, clipScale);
            scaleArray(dAOut, clipScale);
            scaleArray(dAHidRaw, clipScale);
            scaleArray(dSharedRaw, clipScale);
        }

        // 6. Apply Adam Updates Across All Layers
        valueOut.backwardAndUpdateAdam(vHidAct, dVOut, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
        valueFc.backwardAndUpdateAdam(sharedAct, dVHidRaw, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);

        advOut.backwardAndUpdateAdam(aHidAct, dAOut, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
        advFc.backwardAndUpdateAdam(sharedAct, dAHidRaw, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);

        sharedFc1.backwardAndUpdateAdam(state, dSharedRaw, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
    }

    private static double denseGradNormSq(double[] input, double[] dOut) {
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

    private static void scaleArray(double[] arr, double scale) {
        for (int i = 0; i < arr.length; i++) {
            arr[i] *= scale;
        }
    }

    @Override
    public void saveModel(DataOutputStream dos) throws IOException {
        dos.writeInt(t);
        sharedFc1.save(dos);
        valueFc.save(dos);
        valueOut.save(dos);
        advFc.save(dos);
        advOut.save(dos);
    }

    @Override
    public void loadModel(DataInputStream dis) throws IOException {
        this.t = dis.readInt();
        sharedFc1.load(dis);
        valueFc.load(dis);
        valueOut.load(dis);
        advFc.load(dis);
        advOut.load(dis);
        if (evalMode) {
            setEvalMode(true);
        }
    }
}
