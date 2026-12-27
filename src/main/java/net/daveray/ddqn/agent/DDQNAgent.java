package net.daveray.ddqn.agent;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.util.List;
import java.util.Objects;
import java.util.Random;

import net.daveray.ddqn.eps.EpsilonPolicy;
import net.daveray.ddqn.eps.EpsilonPolicy.RunMode;
import net.daveray.ddqn.net.NetworkArchitecture;
import net.daveray.ddqn.net.NetworkConfig;
import net.daveray.ddqn.net.QNetwork;
import net.daveray.ddqn.per.NStepBuffer;
import net.daveray.ddqn.per.PrioritizedReplayBuffer;

public class DDQNAgent {

    // Magic header "DDQN" (0x4444514E) to distinguish versioned checkpoints from legacy raw-t files
    public static final int CHECKPOINT_MAGIC = 0x4444514E;

    private final int actionDim;
    private final NetworkConfig networkConfig;
    private final NetworkArchitecture architecture;
    private final QNetwork onlineNet;
    private final QNetwork targetNet;
    private final int memoryCapacity = 50_000;

    private final PrioritizedReplayBuffer replayBuffer;
    private final NStepBuffer nStepBuffer;
    private final int nStep;
    private final EpsilonPolicy epsilonPolicy;
    private final int batchSize = 32;
    private final double gamma = 0.99;
    private final double gammaN;
    private final double learningRate;

    private int stepCounter = 0;
    private final int targetUpdateFreq = 100;
    private final Random rand = new Random(42);

    // 1. Existing 3-arg constructor (unchanged signature)
    public DDQNAgent(int stateDim, int actionDim, int hiddenDim) {
        this(stateDim, actionDim, EpsilonPolicy.forMode(RunMode.BACKTEST),
                NetworkConfig.singleDefault().withHiddenDim(hiddenDim));
    }

    // 2. Existing 4-arg constructor (unchanged signature)
    public DDQNAgent(int stateDim, int actionDim, int hiddenDim, EpsilonPolicy epsilonPolicy) {
        this(stateDim, actionDim, epsilonPolicy,
                NetworkConfig.singleDefault().withHiddenDim(hiddenDim));
    }

    // 3. Canonical NetworkConfig constructor
    public DDQNAgent(int stateDim, int actionDim, EpsilonPolicy epsilonPolicy, NetworkConfig config) {
        this.actionDim = actionDim;
        this.epsilonPolicy = Objects.requireNonNull(epsilonPolicy, "epsilonPolicy must not be null");
        this.networkConfig = Objects.requireNonNull(config, "networkConfig must not be null");
        this.architecture = config.architecture();
        this.learningRate = config.learningRate();
        this.nStep = Math.max(1, config.nStep());
        this.gammaN = Math.pow(gamma, this.nStep);

        this.onlineNet = config.createNetwork(stateDim, actionDim, rand);
        this.targetNet = config.createNetwork(stateDim, actionDim, rand);
        this.targetNet.updateFrom(onlineNet);

        boolean deterministicEval = (epsilonPolicy.runMode() == RunMode.LIVE || epsilonPolicy.runMode() == RunMode.EVAL);
        this.onlineNet.setEvalMode(deterministicEval);
        this.targetNet.setEvalMode(deterministicEval);

        this.replayBuffer = new PrioritizedReplayBuffer(memoryCapacity);
        this.nStepBuffer = (this.nStep > 1) ? new NStepBuffer(this.nStep, gamma) : null;
    }

    public NetworkArchitecture getArchitecture() {
        return this.architecture;
    }

    public NetworkConfig getNetworkConfig() {
        return this.networkConfig;
    }

    public int getNStep() {
        return this.nStep;
    }

    public int getGradientUpdateCount() {
        return this.stepCounter;
    }

    public void resetBuffers() {
        this.replayBuffer.clear();
        if (this.nStepBuffer != null) {
            this.nStepBuffer.clear();
        }
    }

    public QNetwork getOnlineNetwork() {
        return this.onlineNet;
    }

    public EpsilonPolicy getEpsilonPolicy() {
        return this.epsilonPolicy;
    }

    public double getEpsilon() {
        return architecture.usesNoisyNets() ? 0.0 : this.epsilonPolicy.current();
    }

    public int selectAction(double[] state) {
        // When NoisyNets are active, state-dependent parameter noise handles exploration;
        // do not override with uniform random epsilon actions.
        if (!architecture.usesNoisyNets()) {
            double activeEpsilon = epsilonPolicy.current();
            if (activeEpsilon > 0.0 && rand.nextDouble() < activeEpsilon) {
                return rand.nextInt(actionDim);
            }
        }
        double[] qValues = onlineNet.predict(state);
        int maxIdx = 0;
        for (int i = 1; i < qValues.length; i++) {
            if (qValues[i] > qValues[maxIdx]) {
                maxIdx = i;
            }
        }
        return maxIdx;
    }

    public void storeTransition(double[] state, int action, double reward, double[] nextState, boolean done) {
        if (nStepBuffer == null) {
            replayBuffer.add(state, action, reward, nextState, done);
            return;
        }
        List<NStepBuffer.NStepTransition> ready = nStepBuffer.add(state, action, reward, nextState, done);
        for (NStepBuffer.NStepTransition nt : ready) {
            replayBuffer.add(nt.state, nt.action, nt.nStepReward, nt.nextState, nt.done);
        }
    }

    /**
     * Flushes any trailing transitions held in the N-step accumulator at the end of an episode.
     */
    public void flushEpisode() {
        if (nStepBuffer == null) {
            return;
        }
        List<NStepBuffer.NStepTransition> remaining = nStepBuffer.flush();
        for (NStepBuffer.NStepTransition nt : remaining) {
            replayBuffer.add(nt.state, nt.action, nt.nStepReward, nt.nextState, nt.done);
        }
    }

    public void train() {
        if (replayBuffer.getSize() < batchSize) return;

        // Resample factorized Gaussian noise for NoisyNet layers each training iteration
        if (architecture.usesNoisyNets()) {
            onlineNet.resetNoise(rand);
            targetNet.resetNoise(rand);
        }

        PrioritizedReplayBuffer.BatchSamples batch = replayBuffer.sample(batchSize, rand);
        double[] newTdErrors = new double[batchSize];

        for (int b = 0; b < batchSize; b++) {
            PrioritizedReplayBuffer.Transition t = batch.transitions[b];

            if (architecture.isDistributional()) {
                newTdErrors[b] = onlineNet.trainDistributionalStep(
                        t.state, t.action, t.reward, t.nextState, t.done,
                        gammaN, targetNet, learningRate, batch.weights[b], rand
                );
                continue;
            }

            double[] currentQ = onlineNet.predict(t.state);
            double oldActionValue = currentQ[t.action];

            double targetValue;
            if (t.done) {
                targetValue = t.reward;
            } else {
                double[] nextOnlineQ = onlineNet.predict(t.nextState);
                int bestNextAction = 0;
                for (int i = 1; i < nextOnlineQ.length; i++) {
                    if (nextOnlineQ[i] > nextOnlineQ[bestNextAction]) {
                        bestNextAction = i;
                    }
                }

                double[] nextTargetQ = targetNet.predict(t.nextState);
                targetValue = t.reward + gammaN * nextTargetQ[bestNextAction];
            }

            newTdErrors[b] = targetValue - oldActionValue;

            double[] targetVector = currentQ.clone();
            targetVector[t.action] = targetValue;

            onlineNet.trainStep(t.state, targetVector, learningRate, batch.weights[b]);
        }

        replayBuffer.updatePriorities(batch.indices, newTdErrors);
        if (!architecture.usesNoisyNets()) {
            epsilonPolicy.stepDecay();
        }

        stepCounter++;
        if (stepCounter % targetUpdateFreq == 0) {
            targetNet.updateFrom(onlineNet);
        }
    }

    public void saveWeights(String filePath) {
        File targetFile = new File(filePath);
        if (targetFile.getParentFile() != null && !targetFile.getParentFile().exists()) {
            targetFile.getParentFile().mkdirs();
        }

        try (DataOutputStream dos = new DataOutputStream(new BufferedOutputStream(new FileOutputStream(targetFile)))) {
            dos.writeInt(CHECKPOINT_MAGIC);
            dos.writeInt(architecture.typeId());
            onlineNet.saveModel(dos);
            epsilonPolicy.writeTo(dos);
            System.out.printf("[MODEL] [%s] Weights, Adam states, and policy saved to: %s%n",
                    architecture, filePath);
        } catch (IOException e) {
            System.err.println("[ERROR] Failed to serialize model weights: " + e.getMessage());
        }
    }

    public boolean loadWeights(String filePath) {
        File file = new File(filePath);
        if (!file.exists()) {
            System.out.printf("[MODEL] [%s] No existing checkpoint found at %s. Policy: %s%n",
                    architecture, filePath, epsilonPolicy.describeState());
            return false;
        }

        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(new FileInputStream(file)))) {
            int firstInt = dis.readInt();

            if (firstInt == CHECKPOINT_MAGIC) {
                int fileArchId = dis.readInt();
                NetworkArchitecture fileArch = NetworkArchitecture.fromTypeId(fileArchId);
                if (fileArch != this.architecture) {
                    System.err.printf("[ERROR] Checkpoint %s is %s but agent is configured for %s. Starting fresh.%n",
                            filePath, fileArch, this.architecture);
                    return false;
                }
                onlineNet.loadModel(dis);
            } else {
                // Legacy checkpoint without magic header: firstInt was Adam step counter t for SINGLE network
                if (this.architecture != NetworkArchitecture.SINGLE) {
                    System.err.printf("[ERROR] Legacy checkpoint %s is SINGLE-stream; cannot load into %s. Starting fresh.%n",
                            filePath, this.architecture);
                    return false;
                }
                onlineNet.loadLegacyModel(dis, firstInt);
            }

            targetNet.updateFrom(onlineNet);

            boolean deterministicEval = (epsilonPolicy.runMode() == RunMode.LIVE || epsilonPolicy.runMode() == RunMode.EVAL);
            onlineNet.setEvalMode(deterministicEval);
            targetNet.setEvalMode(deterministicEval);

            if (dis.available() >= 16) {
                epsilonPolicy.readFrom(dis);
            } else {
                epsilonPolicy.onLegacyCheckpointLoaded();
            }

            System.out.printf("[MODEL] [%s] Restored checkpoint: %s | Policy: %s%n",
                    architecture, filePath, epsilonPolicy.describeState());
            return true;
        } catch (IOException e) {
            System.err.println("[ERROR] Malformed or corrupt checkpoint file. Starting fresh: " + e.getMessage());
            return false;
        }
    }
}
