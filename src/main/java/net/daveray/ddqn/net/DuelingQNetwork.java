package net.daveray.ddqn.net;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Random;

/**
 * Dueling Q-Network Architecture (Wang et al., 2016).
 * Splits after a shared feature layer into separate Value V(s) and Advantage A(s, a) streams,
 * combines them via Equation (9) mean-subtraction aggregation, rescales shared-layer gradients
 * by 1/sqrt(2), and applies L2 gradient norm clipping (<= 10.0) for PER stability.
 */
public class DuelingQNetwork implements QNetwork {

    public record StreamDecomposition(double stateValue, double[] advantages, double[] qValues) {}

    private static final double INV_SQRT_2 = 1.0 / Math.sqrt(2.0);
    private static final double MAX_GRAD_NORM = 10.0;

    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.999;
    private static final double EPS = 1e-8;

    public final DenseLayer sharedFc1; // stateDim -> hiddenDim
    public final DenseLayer valueFc;   // hiddenDim -> streamDim
    public final DenseLayer valueOut;  // streamDim -> 1
    public final DenseLayer advFc;     // hiddenDim -> streamDim
    public final DenseLayer advOut;    // streamDim -> actionDim

    private final int actionDim;
    private int t = 0;

    public DuelingQNetwork(int stateDim, int hiddenDim, int actionDim, Random rand) {
        this.actionDim = actionDim;
        // Split hiddenDim into two equal streams (e.g., 64 -> 32 + 32) to match single-stream parameter budget
        int streamDim = Math.max(16, hiddenDim / 2);

        this.sharedFc1 = new DenseLayer(stateDim, hiddenDim, rand);
        this.valueFc = new DenseLayer(hiddenDim, streamDim, rand);
        this.valueOut = new DenseLayer(streamDim, 1, rand);
        this.advFc = new DenseLayer(hiddenDim, streamDim, rand);
        this.advOut = new DenseLayer(streamDim, actionDim, rand);
    }

    @Override
    public NetworkArchitecture architecture() {
        return NetworkArchitecture.DUELING;
    }

    @Override
    public double[] predict(double[] state) {
        return evaluateStreams(state).qValues();
    }

    /**
     * Computes V(s), A(s, a), and aggregated Q(s, a) via Equation (9) for inference and diagnostics.
     */
    public StreamDecomposition evaluateStreams(double[] state) {
        double[] sharedAct = sharedFc1.forward(state);
        QNetwork.relu(sharedAct);

        // Value stream V(s)
        double[] vHid = valueFc.forward(sharedAct);
        QNetwork.relu(vHid);
        double stateValue = valueOut.forward(vHid)[0];

        // Advantage stream A(s, a)
        double[] aHid = advFc.forward(sharedAct);
        QNetwork.relu(aHid);
        double[] advantages = advOut.forward(aHid);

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
        if (!(source instanceof DuelingQNetwork other)) {
            throw new IllegalArgumentException("Cannot copy weights from " + source.architecture() + " into DUELING");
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

        // 1. Forward Pass with Activation Caches
        double[] sharedRaw = sharedFc1.forward(state);
        double[] sharedAct = sharedRaw.clone();
        QNetwork.relu(sharedAct);

        double[] vHidRaw = valueFc.forward(sharedAct);
        double[] vHidAct = vHidRaw.clone();
        QNetwork.relu(vHidAct);
        double stateValue = valueOut.forward(vHidAct)[0];

        double[] aHidRaw = advFc.forward(sharedAct);
        double[] aHidAct = aHidRaw.clone();
        QNetwork.relu(aHidAct);
        double[] advantages = advOut.forward(aHidAct);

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

        // 3. Exact Backward Pass Through Equation (9) Aggregation Module:
        // dL/dV = sum_a (dL/dQ_a)
        // dL/dA_a = dL/dQ_a - (1 / |A|) * sum_{a'} (dL/dQ_{a'})
        double[] dVOut = new double[]{sumDQ};
        double[] dAOut = new double[actionDim];
        for (int a = 0; a < actionDim; a++) {
            dAOut[a] = dQ[a] - (sumDQ / actionDim);
        }

        // 4. Compute Pre-Update Activation Gradients for Both Streams to Find Combined Trunk Gradient
        double[] dVHidAct = backpropInputOnly(valueOut, dVOut);
        double[] dVHidRaw = QNetwork.reluBackward(vHidRaw, dVHidAct);
        double[] dSharedFromV = backpropInputOnly(valueFc, dVHidRaw);

        double[] dAHidAct = backpropInputOnly(advOut, dAOut);
        double[] dAHidRaw = QNetwork.reluBackward(aHidRaw, dAHidAct);
        double[] dSharedFromA = backpropInputOnly(advFc, dAHidRaw);

        // Rescale combined gradient entering the shared feature layer by 1 / sqrt(2) (Section 4.2)
        double[] dSharedAct = new double[sharedAct.length];
        for (int i = 0; i < dSharedAct.length; i++) {
            dSharedAct[i] = (dSharedFromV[i] + dSharedFromA[i]) * INV_SQRT_2;
        }
        double[] dSharedRaw = QNetwork.reluBackward(sharedRaw, dSharedAct);

        // 5. Compute Global L2 Gradient Norm Clipping Factor (<= 10.0) for PER + Dueling Stability
        double gradNormSq = 0.0;
        gradNormSq += layerGradNormSq(vHidAct, dVOut);
        gradNormSq += layerGradNormSq(sharedAct, dVHidRaw);
        gradNormSq += layerGradNormSq(aHidAct, dAOut);
        gradNormSq += layerGradNormSq(sharedAct, dAHidRaw);
        gradNormSq += layerGradNormSq(state, dSharedRaw);

        double gradNorm = Math.sqrt(gradNormSq);
        double clipScale = (gradNorm > MAX_GRAD_NORM) ? (MAX_GRAD_NORM / gradNorm) : 1.0;

        if (clipScale < 1.0) {
            scaleArray(dVOut, clipScale);
            scaleArray(dVHidRaw, clipScale);
            scaleArray(dAOut, clipScale);
            scaleArray(dAHidRaw, clipScale);
            scaleArray(dSharedRaw, clipScale);
        }

        // 6. Apply Adam Parameter Updates Across All Layers
        valueOut.backwardAndUpdateAdam(vHidAct, dVOut, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
        valueFc.backwardAndUpdateAdam(sharedAct, dVHidRaw, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);

        advOut.backwardAndUpdateAdam(aHidAct, dAOut, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
        advFc.backwardAndUpdateAdam(sharedAct, dAHidRaw, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);

        sharedFc1.backwardAndUpdateAdam(state, dSharedRaw, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
    }

    private static double[] backpropInputOnly(DenseLayer layer, double[] dOut) {
        double[] dIn = new double[layer.inputDim];
        for (int i = 0; i < layer.inputDim; i++) {
            double err = 0.0;
            for (int j = 0; j < layer.outputDim; j++) {
                err += dOut[j] * layer.weights[i][j];
            }
            dIn[i] = err;
        }
        return dIn;
    }

    private static double layerGradNormSq(double[] input, double[] dOut) {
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
    }
}
