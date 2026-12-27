package net.daveray.ddqn.net;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.Random;

import net.daveray.ddqn.net.IQNQuantileHelper.DenseGradAccumulator;
import net.daveray.ddqn.net.IQNQuantileHelper.NoisyGradAccumulator;

/**
 * Implicit Quantile Network (Dabney et al., 2018) extending NoisyDuelingQNetwork.
 * Reuses sharedFc1, valueFc, valueOut, advFc, advOut, and noise lifecycle methods
 * while adding cosine quantile embeddings, Hadamard fusion, pairwise Quantile Huber loss,
 * and inference-time CVaR risk distortion.
 */
public class RainbowIQNNetwork extends NoisyDuelingQNetwork {

    public static final int DEFAULT_COSINE_EMBED_DIM = 64;
    public static final int COSINE_EMBEDDING_DIM = DEFAULT_COSINE_EMBED_DIM;

    private static final double INV_SQRT_2 = 1.0 / Math.sqrt(2.0);
    private static final double MAX_GRAD_NORM = 10.0;

    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.999;
    private static final double EPS = 1e-8;

    public final DenseLayer cosineEmbed; // COSINE_EMBEDDING_DIM (64) -> hiddenDim

    private final int hiddenDim;
    private final int actionDim;
    private final int numQuantiles;
    private final double cvarAlpha;

    private int iqnStepT = 0;

    public RainbowIQNNetwork(int stateDim, int hiddenDim, int actionDim,
                             int numQuantiles, double cvarAlpha, double sigmaInit, Random rand) {
        super(stateDim, hiddenDim, actionDim, sigmaInit, rand);
        this.hiddenDim = hiddenDim;
        this.actionDim = actionDim;
        this.numQuantiles = Math.max(1, numQuantiles);
        this.cvarAlpha = (cvarAlpha > 0.0 && cvarAlpha <= 1.0) ? cvarAlpha : 1.0;
        this.cosineEmbed = new DenseLayer(COSINE_EMBEDDING_DIM, hiddenDim, rand);
    }

    @Override
    public NetworkArchitecture architecture() {
        return NetworkArchitecture.RAINBOW_IQN;
    }

    private double[] evaluateQuantileQ(double[] sharedAct, double tau, boolean deterministic) {
        double[] cosBasis = IQNQuantileHelper.computeCosineBasis(tau, COSINE_EMBEDDING_DIM);
        double[] phi = cosineEmbed.forward(cosBasis);
        QNetwork.relu(phi);

        double[] fused = IQNQuantileHelper.hadamardFuse(sharedAct, phi);

        double[] vHid = valueFc.forward(fused, deterministic);
        QNetwork.relu(vHid);
        double vVal = valueOut.forward(vHid, deterministic)[0];

        double[] aHid = advFc.forward(fused, deterministic);
        QNetwork.relu(aHid);
        double[] adv = advOut.forward(aHid, deterministic);

        double meanAdv = 0.0;
        for (double a : adv) {
            meanAdv += a;
        }
        meanAdv /= actionDim;

        double[] qTau = new double[actionDim];
        for (int a = 0; a < actionDim; a++) {
            qTau[a] = vVal + (adv[a] - meanAdv);
        }
        return qTau;
    }

    @Override
    public double[] predict(double[] state) {
        boolean deterministic = isEvalMode();
        double[] sharedAct = sharedFc1.forward(state);
        QNetwork.relu(sharedAct);

        double[] avgQ = new double[actionDim];
        double upperAlpha = deterministic ? cvarAlpha : 1.0;

        for (int i = 0; i < numQuantiles; i++) {
            double midpoint = (i + 0.5) / numQuantiles;
            double tau = midpoint * upperAlpha;
            double[] qTau = evaluateQuantileQ(sharedAct, tau, deterministic);
            for (int a = 0; a < actionDim; a++) {
                avgQ[a] += qTau[a];
            }
        }

        for (int a = 0; a < actionDim; a++) {
            avgQ[a] /= numQuantiles;
        }
        return avgQ;
    }

    @Override
    public void trainStep(double[] state, double[] targetQ, double lr, double isWeight) {
        throw new UnsupportedOperationException("Use trainDistributionalStep for RAINBOW_IQN");
    }

    @Override
    public double trainDistributionalStep(double[] state, int action, double reward, double[] nextState,
                                          boolean done, double discountFactor, QNetwork targetNet,
                                          double lr, double isWeight, Random rand) {
        if (!(targetNet instanceof RainbowIQNNetwork targetIqn)) {
            throw new IllegalArgumentException("targetNet must be RainbowIQNNetwork");
        }

        iqnStepT++;
        double effectiveLr = lr * isWeight;
        double biasCorrection1 = 1.0 - Math.pow(BETA1, iqnStepT);
        double biasCorrection2 = 1.0 - Math.pow(BETA2, iqnStepT);

        int N = this.numQuantiles;
        double[] taus = new double[N];
        double[] targetTaus = new double[N];
        for (int i = 0; i < N; i++) {
            taus[i] = rand.nextDouble();
            targetTaus[i] = rand.nextDouble();
        }

        // 1. Double-DQN Target Quantile Distribution
        double[] targetQuantileValues = new double[N];
        if (done) {
            java.util.Arrays.fill(targetQuantileValues, reward);
        } else {
            double[] nextSharedOnline = this.sharedFc1.forward(nextState);
            QNetwork.relu(nextSharedOnline);

            double[] onlineNextMeanQ = new double[actionDim];
            for (int j = 0; j < N; j++) {
                double[] qNext = this.evaluateQuantileQ(nextSharedOnline, targetTaus[j], false);
                for (int a = 0; a < actionDim; a++) {
                    onlineNextMeanQ[a] += qNext[a];
                }
            }
            int bestNextAction = 0;
            for (int a = 1; a < actionDim; a++) {
                if (onlineNextMeanQ[a] > onlineNextMeanQ[bestNextAction]) {
                    bestNextAction = a;
                }
            }

            double[] nextSharedTarget = targetIqn.sharedFc1.forward(nextState);
            QNetwork.relu(nextSharedTarget);
            for (int j = 0; j < N; j++) {
                double[] qTargetNext = targetIqn.evaluateQuantileQ(nextSharedTarget, targetTaus[j], false);
                targetQuantileValues[j] = reward + discountFactor * qTargetNext[bestNextAction];
            }
        }

        // 2. Online Forward Pass across N sampled quantiles
        double[] sharedRaw = sharedFc1.forward(state);
        double[] sharedAct = sharedRaw.clone();
        QNetwork.relu(sharedAct);

        double[][] cosBases = new double[N][];
        double[][] phiRaws = new double[N][];
        double[][] phiActs = new double[N][];
        double[][] fusedStates = new double[N][];
        double[][] vHidRaws = new double[N][];
        double[][] vHidActs = new double[N][];
        double[][] aHidRaws = new double[N][];
        double[][] aHidActs = new double[N][];
        double[] onlineChosenQ = new double[N];

        for (int i = 0; i < N; i++) {
            cosBases[i] = IQNQuantileHelper.computeCosineBasis(taus[i], COSINE_EMBEDDING_DIM);
            phiRaws[i] = cosineEmbed.forward(cosBases[i]);
            phiActs[i] = phiRaws[i].clone();
            QNetwork.relu(phiActs[i]);

            fusedStates[i] = IQNQuantileHelper.hadamardFuse(sharedAct, phiActs[i]);

            vHidRaws[i] = valueFc.forward(fusedStates[i], false);
            vHidActs[i] = vHidRaws[i].clone();
            QNetwork.relu(vHidActs[i]);
            double vVal = valueOut.forward(vHidActs[i], false)[0];

            aHidRaws[i] = advFc.forward(fusedStates[i], false);
            aHidActs[i] = aHidRaws[i].clone();
            QNetwork.relu(aHidActs[i]);
            double[] adv = advOut.forward(aHidActs[i], false);

            double meanAdv = 0.0;
            for (double a : adv) {
                meanAdv += a;
            }
            meanAdv /= actionDim;

            onlineChosenQ[i] = vVal + (adv[action] - meanAdv);
        }

        // 3. Pairwise Quantile Huber Loss Gradients
        double[] dChosenQ = new double[N];
        double meanTdError = IQNQuantileHelper.computePairwiseHuberGradients(
                onlineChosenQ, targetQuantileValues, taus, dChosenQ);

        // 4. Accumulate Gradients across all N quantiles via IQNQuantileHelper
        NoisyGradAccumulator vOutAcc = new NoisyGradAccumulator(valueOut);
        NoisyGradAccumulator vFcAcc = new NoisyGradAccumulator(valueFc);
        NoisyGradAccumulator aOutAcc = new NoisyGradAccumulator(advOut);
        NoisyGradAccumulator aFcAcc = new NoisyGradAccumulator(advFc);
        DenseGradAccumulator cosAcc = new DenseGradAccumulator(cosineEmbed);

        double[] dSharedActTotal = new double[hiddenDim];

        for (int i = 0; i < N; i++) {
            double gQ = dChosenQ[i];
            double[] dVOut = new double[]{gQ};
            double[] dAOut = new double[actionDim];
            for (int a = 0; a < actionDim; a++) {
                dAOut[a] = (a == action) ? (gQ * (1.0 - 1.0 / actionDim)) : (-gQ / actionDim);
            }

            double[] dVHidAct = vOutAcc.accumulate(vHidActs[i], dVOut, false);
            double[] dVHidRaw = QNetwork.reluBackward(vHidRaws[i], dVHidAct);
            double[] dFusedFromV = vFcAcc.accumulate(fusedStates[i], dVHidRaw, false);

            double[] dAHidAct = aOutAcc.accumulate(aHidActs[i], dAOut, false);
            double[] dAHidRaw = QNetwork.reluBackward(aHidRaws[i], dAHidAct);
            double[] dFusedFromA = aFcAcc.accumulate(fusedStates[i], dAHidRaw, false);

            double[] dPhiAct = new double[hiddenDim];
            for (int d = 0; d < hiddenDim; d++) {
                double dFused = (dFusedFromV[d] + dFusedFromA[d]) * INV_SQRT_2;
                dSharedActTotal[d] += dFused * phiActs[i][d];
                dPhiAct[d] = dFused * sharedAct[d];
            }

            double[] dPhiRaw = QNetwork.reluBackward(phiRaws[i], dPhiAct);
            cosAcc.accumulate(cosBases[i], dPhiRaw);
        }

        double[] dSharedRaw = QNetwork.reluBackward(sharedRaw, dSharedActTotal);

        // 5. Global L2 Gradient Norm Clipping (<= 10.0)
        double gradNormSq = vOutAcc.gradNormSq()
                + vFcAcc.gradNormSq()
                + aOutAcc.gradNormSq()
                + aFcAcc.gradNormSq()
                + cosAcc.gradNormSq()
                + IQNQuantileHelper.denseInputGradNormSq(state, dSharedRaw);

        double gradNorm = Math.sqrt(gradNormSq);
        double clipScale = (gradNorm > MAX_GRAD_NORM) ? (MAX_GRAD_NORM / gradNorm) : 1.0;

        if (clipScale < 1.0) {
            vOutAcc.scale(clipScale);
            vFcAcc.scale(clipScale);
            aOutAcc.scale(clipScale);
            aFcAcc.scale(clipScale);
            cosAcc.scale(clipScale);
            for (int i = 0; i < dSharedRaw.length; i++) {
                dSharedRaw[i] *= clipScale;
            }
        }

        // 6. Apply Adam Updates
        vOutAcc.applyAdam(effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
        vFcAcc.applyAdam(effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
        aOutAcc.applyAdam(effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
        aFcAcc.applyAdam(effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
        cosAcc.applyAdam(effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);
        sharedFc1.backwardAndUpdateAdam(state, dSharedRaw, effectiveLr, BETA1, BETA2, biasCorrection1, biasCorrection2, EPS);

        return meanTdError;
    }

    @Override
    public void updateFrom(QNetwork source) {
        if (!(source instanceof RainbowIQNNetwork other)) {
            throw new IllegalArgumentException("Cannot copy weights from " + source.architecture() + " into RAINBOW_IQN");
        }
        super.updateFrom(other);
        this.cosineEmbed.copyFrom(other.cosineEmbed);
    }

    @Override
    public void saveModel(DataOutputStream dos) throws IOException {
        dos.writeInt(iqnStepT);
        sharedFc1.save(dos);
        cosineEmbed.save(dos);
        valueFc.save(dos);
        valueOut.save(dos);
        advFc.save(dos);
        advOut.save(dos);
    }

    @Override
    public void loadModel(DataInputStream dis) throws IOException {
        this.iqnStepT = dis.readInt();
        sharedFc1.load(dis);
        cosineEmbed.load(dis);
        valueFc.load(dis);
        valueOut.load(dis);
        advFc.load(dis);
        advOut.load(dis);
        if (isEvalMode()) {
            setEvalMode(true);
        }
    }
}
