package net.daveray.ddqn.net;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Random;

/**
 * Standard Single-Stream Q-Network (stateDim -> hiddenDim -> hiddenDim -> actionDim).
 */
public class SingleStreamQNetwork implements QNetwork {

    public final DenseLayer fc1;
    public final DenseLayer fc2;
    public final DenseLayer out;
    private int t = 0;

    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.999;
    private static final double EPS = 1e-8;

    public SingleStreamQNetwork(int stateDim, int hiddenDim, int actionDim, Random rand) {
        this.fc1 = new DenseLayer(stateDim, hiddenDim, rand);
        this.fc2 = new DenseLayer(hiddenDim, hiddenDim, rand);
        this.out = new DenseLayer(hiddenDim, actionDim, rand);
    }

    @Override
    public NetworkArchitecture architecture() {
        return NetworkArchitecture.SINGLE;
    }

    @Override
    public double[] predict(double[] state) {
        double[] h1 = fc1.forward(state);
        QNetwork.relu(h1);
        double[] h2 = fc2.forward(h1);
        QNetwork.relu(h2);
        return out.forward(h2);
    }

    @Override
    public void updateFrom(QNetwork source) {
        if (!(source instanceof SingleStreamQNetwork other)) {
            throw new IllegalArgumentException("Cannot copy weights from " + source.architecture() + " into SINGLE");
        }
        this.fc1.copyFrom(other.fc1);
        this.fc2.copyFrom(other.fc2);
        this.out.copyFrom(other.out);
    }

    @Override
    public void trainStep(double[] state, double[] targetQ, double lr, double isWeight) {
        t++;
        double effectiveLr = lr * isWeight;
        double biasCorrection1 = 1.0 - Math.pow(BETA1, t);
        double biasCorrection2 = 1.0 - Math.pow(BETA2, t);

        // 1. Forward Pass Cache
        double[] h1Raw = fc1.forward(state);
        double[] h1Act = h1Raw.clone();
        QNetwork.relu(h1Act);

        double[] h2Raw = fc2.forward(h1Act);
        double[] h2Act = h2Raw.clone();
        QNetwork.relu(h2Act);

        double[] predQ = out.forward(h2Act);

        // 2. Output Layer Gradients (MSE derivative: pred - target)
        double[] dOut = new double[predQ.length];
        for (int i = 0; i < dOut.length; i++) {
            dOut[i] = predQ[i] - targetQ[i];
        }

        // 3. Backprop through out -> fc2 -> fc1
        double[] dH2Act = out.backwardAndUpdateAdam(h2Act, dOut, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
        double[] dH2Raw = QNetwork.reluBackward(h2Raw, dH2Act);

        double[] dH1Act = fc2.backwardAndUpdateAdam(h1Act, dH2Raw, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
        double[] dH1Raw = QNetwork.reluBackward(h1Raw, dH1Act);

        fc1.backwardAndUpdateAdam(state, dH1Raw, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
    }

    @Override
    public void saveModel(DataOutputStream dos) throws IOException {
        dos.writeInt(t);
        fc1.save(dos);
        fc2.save(dos);
        out.save(dos);
    }

    @Override
    public void loadModel(DataInputStream dis) throws IOException {
        this.t = dis.readInt();
        fc1.load(dis);
        fc2.load(dis);
        out.load(dis);
    }

    @Override
    public void loadLegacyModel(DataInputStream dis, int alreadyReadStepT) throws IOException {
        this.t = alreadyReadStepT;
        fc1.load(dis);
        fc2.load(dis);
        out.load(dis);
    }
}
