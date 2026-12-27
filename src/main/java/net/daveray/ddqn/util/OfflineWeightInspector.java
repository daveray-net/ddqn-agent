package net.daveray.ddqn.util;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.EOFException;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;

import net.daveray.ddqn.agent.DDQNAgent;
import net.daveray.ddqn.net.NetworkArchitecture;
import net.daveray.ddqn.net.RainbowIQNNetwork;

/**
 * Offline binary checkpoint inspector aligned with DenseLayer, NoisyDenseLayer,
 * SingleStreamQNetwork, DuelingQNetwork, NoisyDuelingQNetwork, and RainbowIQNNetwork binary streams.
 * Reports inferred input stateDim, network layer topology summary, weight/bias statistics,
 * sigma noise scale diagnostics, static ReLU health, and NoisyNet-aware epsilon policy status.
 */
public class OfflineWeightInspector {
    private static final int DEFAULT_HIDDEN_DIM = 64;
    private static final int DEFAULT_ACTION_DIM = 3;
    private static final double ZERO_EPS = 1e-6;

    public static void main(String[] args) {
        String path = (args.length > 0 && !args[0].isBlank())
                ? args[0]
                : NetworkArchitecture.NOISY_DUELING.defaultWeightsPath();
        int hiddenDim = (args.length > 2 && !args[2].isBlank()) ? Integer.parseInt(args[2]) : DEFAULT_HIDDEN_DIM;
        int actionDim = (args.length > 3 && !args[3].isBlank()) ? Integer.parseInt(args[3]) : DEFAULT_ACTION_DIM;

        File file = new File(path);
        System.out.println("Inspecting file: " + file.getPath());

        if (!file.exists()) {
            System.out.println("Error: Target weights file not found: " + file.getPath());
            return;
        }

        long fileSize = file.length();

        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(new FileInputStream(file)))) {
            System.out.println("=== OFFLINE BINARY WEIGHT MATRIX HEALTH REPORT ===");

            int firstInt = dis.readInt();
            NetworkArchitecture arch;
            int globalStep;
            boolean hasMagic;

            if (firstInt == DDQNAgent.CHECKPOINT_MAGIC) {
                hasMagic = true;
                int archId = dis.readInt();
                arch = NetworkArchitecture.fromTypeId(archId);
                globalStep = dis.readInt();
                System.out.printf("Checkpoint Format : Versioned DDQN (%s)%n", arch);
            } else {
                hasMagic = false;
                arch = NetworkArchitecture.SINGLE;
                globalStep = firstInt;
                System.out.println("Checkpoint Format : Legacy Headerless (SINGLE)");
            }

            int stateDim;
            String stateDimSource;
            if (args.length > 1 && !args[1].isBlank()) {
                stateDim = Integer.parseInt(args[1]);
                stateDimSource = "CLI explicit";
            } else {
                stateDim = inferStateDim(fileSize, hasMagic, arch, hiddenDim, actionDim);
                stateDimSource = "inferred from file size";
            }

            if (stateDim <= 0) {
                System.out.printf("Error: Unable to infer valid stateDim from file size (%d bytes). Pass stateDim explicitly.%n", fileSize);
                return;
            }

            System.out.printf("Checkpoint File Size             : %,d bytes (%.2f KB)%n", fileSize, fileSize / 1024.0);
            System.out.printf("Restored Optimization Counter (t): %d%n", globalStep);
            System.out.printf("Input State Dimension (stateDim) : %d (%s)%n", stateDim, stateDimSource);
            printTopologySummary(arch, stateDim, hiddenDim, actionDim);
            System.out.println();

            if (arch == NetworkArchitecture.RAINBOW_IQN) {
                int streamDim = Math.max(16, hiddenDim / 2);
                analyzeLayerBinaryStream(dis, "Shared Feature Layer (sharedFc1)", stateDim, hiddenDim, true);
                analyzeLayerBinaryStream(dis, "Cosine Quantile Embedding (cosineEmbed)",
                        RainbowIQNNetwork.COSINE_EMBEDDING_DIM, hiddenDim, true);
                analyzeNoisyLayerBinaryStream(dis, "Noisy Value Stream Hidden (valueFc)", hiddenDim, streamDim, true);
                analyzeNoisyLayerBinaryStream(dis, "Noisy Value Stream Output (valueOut)", streamDim, 1, false);
                analyzeNoisyLayerBinaryStream(dis, "Noisy Advantage Stream Hidden (advFc)", hiddenDim, streamDim, true);
                analyzeNoisyLayerBinaryStream(dis, "Noisy Advantage Stream Output (advOut)", streamDim, actionDim, false);
            } else if (arch == NetworkArchitecture.NOISY_DUELING) {
                int streamDim = Math.max(16, hiddenDim / 2);
                analyzeLayerBinaryStream(dis, "Shared Feature Layer (sharedFc1)", stateDim, hiddenDim, true);
                analyzeNoisyLayerBinaryStream(dis, "Noisy Value Stream Hidden (valueFc)", hiddenDim, streamDim, true);
                analyzeNoisyLayerBinaryStream(dis, "Noisy Value Stream Output (valueOut)", streamDim, 1, false);
                analyzeNoisyLayerBinaryStream(dis, "Noisy Advantage Stream Hidden (advFc)", hiddenDim, streamDim, true);
                analyzeNoisyLayerBinaryStream(dis, "Noisy Advantage Stream Output (advOut)", streamDim, actionDim, false);
            } else if (arch == NetworkArchitecture.DUELING) {
                int streamDim = Math.max(16, hiddenDim / 2);
                analyzeLayerBinaryStream(dis, "Shared Feature Layer (sharedFc1)", stateDim, hiddenDim, true);
                analyzeLayerBinaryStream(dis, "Value Stream Hidden (valueFc)", hiddenDim, streamDim, true);
                analyzeLayerBinaryStream(dis, "Value Stream Output (valueOut)", streamDim, 1, false);
                analyzeLayerBinaryStream(dis, "Advantage Stream Hidden (advFc)", hiddenDim, streamDim, true);
                analyzeLayerBinaryStream(dis, "Advantage Stream Output (advOut)", streamDim, actionDim, false);
            } else {
                analyzeLayerBinaryStream(dis, "Fully Connected 1 (fc1)", stateDim, hiddenDim, true);
                analyzeLayerBinaryStream(dis, "Fully Connected 2 (fc2)", hiddenDim, hiddenDim, true);
                analyzeLayerBinaryStream(dis, "Q-Value Output Layer (out)", hiddenDim, actionDim, false);
            }

            try {
                double epsCurrent = dis.readDouble();
                long decaySteps = dis.readLong();
                if (arch.usesNoisyNets()) {
                    System.out.printf("Epsilon Policy State: 0.0000 (NoisyNets Active - raw header: %.4f | decaySteps=%d)%n",
                            epsCurrent, decaySteps);
                } else {
                    System.out.printf("Epsilon Policy State: current=%.4f | decaySteps=%d%n", epsCurrent, decaySteps);
                }
            } catch (EOFException ignored) {
                // Checkpoint does not contain trailing epsilon fields
            }
        } catch (IOException e) {
            System.out.println("End of stream reached or file format corrupted: " + e.getMessage());
        }
    }

    private static void printTopologySummary(NetworkArchitecture arch, int stateDim, int hiddenDim, int actionDim) {
        int streamDim = Math.max(16, hiddenDim / 2);
        System.out.println("Network Layer Structure          :");
        if (arch == NetworkArchitecture.RAINBOW_IQN) {
            int totalParams = (stateDim * hiddenDim + hiddenDim)
                    + (RainbowIQNNetwork.COSINE_EMBEDDING_DIM * hiddenDim + hiddenDim)
                    + 2 * (hiddenDim * streamDim + streamDim)
                    + 2 * (streamDim * 1 + 1)
                    + 2 * (hiddenDim * streamDim + streamDim)
                    + 2 * (streamDim * actionDim + actionDim);
            System.out.printf("  [1] sharedFc1   : Dense [%d -> %d] + ReLU%n", stateDim, hiddenDim);
            System.out.printf("  [2] cosineEmbed : Dense [%d -> %d] + ReLU (Hadamard Fusion)%n",
                    RainbowIQNNetwork.COSINE_EMBEDDING_DIM, hiddenDim);
            System.out.printf("  [3] valueFc     : NoisyDense [%d -> %d] + ReLU%n", hiddenDim, streamDim);
            System.out.printf("  [4] valueOut    : NoisyDense [%d -> 1] (Linear V(s; tau))%n", streamDim);
            System.out.printf("  [5] advFc       : NoisyDense [%d -> %d] + ReLU%n", hiddenDim, streamDim);
            System.out.printf("  [6] advOut      : NoisyDense [%d -> %d] (Linear A(s, a; tau))%n", streamDim, actionDim);
            System.out.printf("  Total Trainable Scalars (incl. Noisy mu/sigma): %,d%n", totalParams);
        } else if (arch == NetworkArchitecture.NOISY_DUELING) {
            int totalParams = (stateDim * hiddenDim + hiddenDim)
                    + 2 * (hiddenDim * streamDim + streamDim)
                    + 2 * (streamDim * 1 + 1)
                    + 2 * (hiddenDim * streamDim + streamDim)
                    + 2 * (streamDim * actionDim + actionDim);
            System.out.printf("  [1] sharedFc1   : Dense [%d -> %d] + ReLU%n", stateDim, hiddenDim);
            System.out.printf("  [2] valueFc     : NoisyDense [%d -> %d] + ReLU%n", hiddenDim, streamDim);
            System.out.printf("  [3] valueOut    : NoisyDense [%d -> 1] (Linear V(s))%n", streamDim);
            System.out.printf("  [4] advFc       : NoisyDense [%d -> %d] + ReLU%n", hiddenDim, streamDim);
            System.out.printf("  [5] advOut      : NoisyDense [%d -> %d] (Linear A(s, a))%n", streamDim, actionDim);
            System.out.printf("  Total Trainable Scalars (incl. Noisy mu/sigma): %,d%n", totalParams);
        } else if (arch == NetworkArchitecture.DUELING) {
            int totalParams = (stateDim * hiddenDim + hiddenDim)
                    + (hiddenDim * streamDim + streamDim)
                    + (streamDim * 1 + 1)
                    + (hiddenDim * streamDim + streamDim)
                    + (streamDim * actionDim + actionDim);
            System.out.printf("  [1] sharedFc1   : Dense [%d -> %d] + ReLU%n", stateDim, hiddenDim);
            System.out.printf("  [2] valueFc     : Dense [%d -> %d] + ReLU%n", hiddenDim, streamDim);
            System.out.printf("  [3] valueOut    : Dense [%d -> 1] (Linear V(s))%n", streamDim);
            System.out.printf("  [4] advFc       : Dense [%d -> %d] + ReLU%n", hiddenDim, streamDim);
            System.out.printf("  [5] advOut      : Dense [%d -> %d] (Linear A(s, a))%n", streamDim, actionDim);
            System.out.printf("  Total Trainable Scalars: %,d%n", totalParams);
        } else {
            int totalParams = (stateDim * hiddenDim + hiddenDim)
                    + (hiddenDim * hiddenDim + hiddenDim)
                    + (hiddenDim * actionDim + actionDim);
            System.out.printf("  [1] fc1         : Dense [%d -> %d] + ReLU%n", stateDim, hiddenDim);
            System.out.printf("  [2] fc2         : Dense [%d -> %d] + ReLU%n", hiddenDim, hiddenDim);
            System.out.printf("  [3] out         : Dense [%d -> %d] (Linear Q(s, a))%n", hiddenDim, actionDim);
            System.out.printf("  Total Trainable Scalars: %,d%n", totalParams);
        }
    }

    private static long denseLayerByteSize(int inputs, int outputs) {
        return 24L * ((long) inputs * outputs + outputs);
    }

    private static long noisyLayerByteSize(int inputs, int outputs) {
        // Each parameter stores (mu, mMu, vMu, sigma, mSigma, vSigma) = 6 doubles = 48 bytes
        return 48L * ((long) inputs * outputs + outputs);
    }

    private static int inferStateDim(long fileSize, boolean hasMagic, NetworkArchitecture arch,
                                     int hiddenDim, int actionDim) {
        long headerBytes = hasMagic ? 12L : 4L;
        long fixedLayerBytes;
        long firstLayerOutputDim = hiddenDim;

        if (arch == NetworkArchitecture.RAINBOW_IQN) {
            int streamDim = Math.max(16, hiddenDim / 2);
            fixedLayerBytes = denseLayerByteSize(RainbowIQNNetwork.COSINE_EMBEDDING_DIM, hiddenDim)
                    + noisyLayerByteSize(hiddenDim, streamDim)
                    + noisyLayerByteSize(streamDim, 1)
                    + noisyLayerByteSize(hiddenDim, streamDim)
                    + noisyLayerByteSize(streamDim, actionDim);
        } else if (arch == NetworkArchitecture.NOISY_DUELING) {
            int streamDim = Math.max(16, hiddenDim / 2);
            fixedLayerBytes = noisyLayerByteSize(hiddenDim, streamDim)
                    + noisyLayerByteSize(streamDim, 1)
                    + noisyLayerByteSize(hiddenDim, streamDim)
                    + noisyLayerByteSize(streamDim, actionDim);
        } else if (arch == NetworkArchitecture.DUELING) {
            int streamDim = Math.max(16, hiddenDim / 2);
            fixedLayerBytes = denseLayerByteSize(hiddenDim, streamDim)
                    + denseLayerByteSize(streamDim, 1)
                    + denseLayerByteSize(hiddenDim, streamDim)
                    + denseLayerByteSize(streamDim, actionDim);
        } else {
            fixedLayerBytes = denseLayerByteSize(hiddenDim, hiddenDim)
                    + denseLayerByteSize(hiddenDim, actionDim);
        }

        long perInputBytes = 24L * firstLayerOutputDim;
        for (long epsBytes : new long[]{16L, 0L}) {
            long remaining = fileSize - headerBytes - fixedLayerBytes - epsBytes;
            long firstLayerTotalBytes = remaining - (24L * firstLayerOutputDim);
            if (firstLayerTotalBytes > 0 && firstLayerTotalBytes % perInputBytes == 0) {
                return (int) (firstLayerTotalBytes / perInputBytes);
            }
        }
        return -1;
    }

    private static void analyzeNoisyLayerBinaryStream(DataInputStream dis, String layerName,
                                                      int inputs, int outputs, boolean followedByRelu) throws IOException {
        if (inputs <= 0 || outputs <= 0) {
            throw new IOException("Invalid dimensions for " + layerName + ": [" + inputs + " x " + outputs + "]");
        }

        double[] weights = new double[inputs * outputs];
        double[] maxAbsInPerOutput = new double[outputs];
        double[] maxAbsOutPerInput = new double[inputs];

        double minWeight = Double.POSITIVE_INFINITY;
        double maxWeight = Double.NEGATIVE_INFINITY;
        double sumWeights = 0.0;
        int validWeightCount = 0;

        double minSigmaW = Double.POSITIVE_INFINITY;
        double maxSigmaW = Double.NEGATIVE_INFINITY;
        double sumAbsSigmaW = 0.0;

        int nanCount = 0;
        int infCount = 0;

        int idx = 0;
        for (int i = 0; i < inputs; i++) {
            for (int j = 0; j < outputs; j++) {
                double muW = dis.readDouble();
                dis.readDouble(); // mMuWeights
                dis.readDouble(); // vMuWeights
                double sigW = dis.readDouble();
                dis.readDouble(); // mSigmaWeights
                dis.readDouble(); // vSigmaWeights

                weights[idx++] = muW;

                if (Double.isNaN(muW) || Double.isNaN(sigW)) {
                    nanCount++;
                } else if (Double.isInfinite(muW) || Double.isInfinite(sigW)) {
                    infCount++;
                } else {
                    if (muW < minWeight) minWeight = muW;
                    if (muW > maxWeight) maxWeight = muW;
                    sumWeights += muW;
                    validWeightCount++;

                    if (sigW < minSigmaW) minSigmaW = sigW;
                    if (sigW > maxSigmaW) maxSigmaW = sigW;
                    sumAbsSigmaW += Math.abs(sigW);

                    double absW = Math.abs(muW);
                    if (absW > maxAbsInPerOutput[j]) maxAbsInPerOutput[j] = absW;
                    if (absW > maxAbsOutPerInput[i]) maxAbsOutPerInput[i] = absW;
                }
            }
        }

        double[] biases = new double[outputs];
        double minBias = Double.POSITIVE_INFINITY;
        double maxBias = Double.NEGATIVE_INFINITY;
        double sumBiases = 0.0;
        int validBiasCount = 0;

        double minSigmaB = Double.POSITIVE_INFINITY;
        double maxSigmaB = Double.NEGATIVE_INFINITY;
        double sumAbsSigmaB = 0.0;

        for (int j = 0; j < outputs; j++) {
            double muB = dis.readDouble();
            dis.readDouble(); // mMuBiases
            dis.readDouble(); // vMuBiases
            double sigB = dis.readDouble();
            dis.readDouble(); // mSigmaBiases
            dis.readDouble(); // vSigmaBiases

            biases[j] = muB;

            if (Double.isNaN(muB) || Double.isNaN(sigB)) {
                nanCount++;
            } else if (Double.isInfinite(muB) || Double.isInfinite(sigB)) {
                infCount++;
            } else {
                if (muB < minBias) minBias = muB;
                if (muB > maxBias) maxBias = muB;
                sumBiases += muB;
                validBiasCount++;

                if (sigB < minSigmaB) minSigmaB = sigB;
                if (sigB > maxSigmaB) maxSigmaB = sigB;
                sumAbsSigmaB += Math.abs(sigB);
            }
        }

        double avgWeight = (validWeightCount > 0) ? (sumWeights / validWeightCount) : Double.NaN;
        double stdWeight = Double.NaN;
        if (validWeightCount > 0) {
            double sqDiffSum = 0.0;
            for (double w : weights) {
                if (Double.isFinite(w)) {
                    double diff = w - avgWeight;
                    sqDiffSum += diff * diff;
                }
            }
            stdWeight = Math.sqrt(sqDiffSum / validWeightCount);
        }

        double avgBias = (validBiasCount > 0) ? (sumBiases / validBiasCount) : Double.NaN;
        double meanAbsSigmaW = (validWeightCount > 0) ? (sumAbsSigmaW / validWeightCount) : Double.NaN;
        double meanAbsSigmaB = (validBiasCount > 0) ? (sumAbsSigmaB / validBiasCount) : Double.NaN;

        int zeroOutInputs = 0;
        for (int i = 0; i < inputs; i++) {
            if (maxAbsOutPerInput[i] < ZERO_EPS) {
                zeroOutInputs++;
            }
        }

        int staticDeadReluCandidates = 0;
        if (followedByRelu) {
            for (int j = 0; j < outputs; j++) {
                boolean finiteBias = Double.isFinite(biases[j]);
                if (maxAbsInPerOutput[j] < ZERO_EPS && (!finiteBias || biases[j] <= ZERO_EPS)) {
                    staticDeadReluCandidates++;
                }
            }
        }

        System.out.printf("Layer Layout: %s [%d x %d]%s%n",
                layerName, inputs, outputs, followedByRelu ? " + ReLU" : " (Linear)");
        System.out.printf("  -> Mu Weights : Min: %.4f | Max: %.4f | Avg: %.4f | StdDev: %.4f%n",
                minWeight, maxWeight, avgWeight, stdWeight);
        System.out.printf("  -> Sig Weights: Min: %.4f | Max: %.4f | Mean|sigma|: %.4f%n",
                minSigmaW, maxSigmaW, meanAbsSigmaW);
        System.out.printf("  -> Mu Biases  : Min: %.4f | Max: %.4f | Avg: %.4f%n",
                minBias, maxBias, avgBias);
        System.out.printf("  -> Sig Biases : Min: %.4f | Max: %.4f | Mean|sigma|: %.4f%n",
                minSigmaB, maxSigmaB, meanAbsSigmaB);

        if (followedByRelu) {
            System.out.printf("  -> Topology   : Static Dead-ReLU Candidates: %d/%d | Zero-Out Inputs: %d/%d%n",
                    staticDeadReluCandidates, outputs, zeroOutInputs, inputs);
        } else {
            System.out.printf("  -> Topology   : Zero-Out Inputs: %d/%d%n",
                    zeroOutInputs, inputs);
        }

        if (nanCount > 0 || infCount > 0) {
            System.out.printf("  [WARNING] Non-finite values detected -> NaN=%d, Inf=%d%n", nanCount, infCount);
        }
        if (staticDeadReluCandidates > 0 || zeroOutInputs > 0) {
            System.out.printf("  [INFO] Flagged %d static dead-ReLU candidate output(s) and %d near-zero input fan-out(s) (threshold=%.0e)%n",
                    staticDeadReluCandidates, zeroOutInputs, ZERO_EPS);
        }
        System.out.println();
    }

    private static void analyzeLayerBinaryStream(DataInputStream dis, String layerName,
                                                 int inputs, int outputs, boolean followedByRelu) throws IOException {
        if (inputs <= 0 || outputs <= 0) {
            throw new IOException("Invalid dimensions for " + layerName + ": [" + inputs + " x " + outputs + "]");
        }

        double[] weights = new double[inputs * outputs];
        double[] maxAbsInPerOutput = new double[outputs];
        double[] maxAbsOutPerInput = new double[inputs];

        double minWeight = Double.POSITIVE_INFINITY;
        double maxWeight = Double.NEGATIVE_INFINITY;
        double sumWeights = 0.0;
        int validWeightCount = 0;
        int nanWeightCount = 0;
        int infWeightCount = 0;

        int idx = 0;
        for (int i = 0; i < inputs; i++) {
            for (int j = 0; j < outputs; j++) {
                double w = dis.readDouble();
                dis.readDouble(); // mWeights
                dis.readDouble(); // vWeights
                weights[idx++] = w;

                if (Double.isNaN(w)) {
                    nanWeightCount++;
                } else if (Double.isInfinite(w)) {
                    infWeightCount++;
                } else {
                    if (w < minWeight) minWeight = w;
                    if (w > maxWeight) maxWeight = w;
                    sumWeights += w;
                    validWeightCount++;

                    double absW = Math.abs(w);
                    if (absW > maxAbsInPerOutput[j]) maxAbsInPerOutput[j] = absW;
                    if (absW > maxAbsOutPerInput[i]) maxAbsOutPerInput[i] = absW;
                }
            }
        }

        double[] biases = new double[outputs];
        double minBias = Double.POSITIVE_INFINITY;
        double maxBias = Double.NEGATIVE_INFINITY;
        double sumBiases = 0.0;
        int validBiasCount = 0;
        int nanBiasCount = 0;
        int infBiasCount = 0;

        for (int j = 0; j < outputs; j++) {
            double b = dis.readDouble();
            dis.readDouble(); // mBias
            dis.readDouble(); // vBias
            biases[j] = b;

            if (Double.isNaN(b)) {
                nanBiasCount++;
            } else if (Double.isInfinite(b)) {
                infBiasCount++;
            } else {
                if (b < minBias) minBias = b;
                if (b > maxBias) maxBias = b;
                sumBiases += b;
                validBiasCount++;
            }
        }

        double avgWeight = (validWeightCount > 0) ? (sumWeights / validWeightCount) : Double.NaN;
        double stdWeight = Double.NaN;
        if (validWeightCount > 0) {
            double sqDiffSum = 0.0;
            for (double w : weights) {
                if (Double.isFinite(w)) {
                    double diff = w - avgWeight;
                    sqDiffSum += diff * diff;
                }
            }
            stdWeight = Math.sqrt(sqDiffSum / validWeightCount);
        }

        double avgBias = (validBiasCount > 0) ? (sumBiases / validBiasCount) : Double.NaN;

        int zeroOutInputs = 0;
        for (int i = 0; i < inputs; i++) {
            if (maxAbsOutPerInput[i] < ZERO_EPS) {
                zeroOutInputs++;
            }
        }

        int staticDeadReluCandidates = 0;
        if (followedByRelu) {
            for (int j = 0; j < outputs; j++) {
                boolean finiteBias = Double.isFinite(biases[j]);
                if (maxAbsInPerOutput[j] < ZERO_EPS && (!finiteBias || biases[j] <= ZERO_EPS)) {
                    staticDeadReluCandidates++;
                }
            }
        }

        System.out.printf("Layer Layout: %s [%d x %d]%s%n",
                layerName, inputs, outputs, followedByRelu ? " + ReLU" : " (Linear)");
        System.out.printf("  -> Weights : Min: %.4f | Max: %.4f | Avg: %.4f | StdDev: %.4f%n",
                minWeight, maxWeight, avgWeight, stdWeight);
        System.out.printf("  -> Biases  : Min: %.4f | Max: %.4f | Avg: %.4f%n",
                minBias, maxBias, avgBias);

        if (followedByRelu) {
            System.out.printf("  -> Topology: Static Dead-ReLU Candidates: %d/%d | Zero-Out Inputs: %d/%d%n",
                    staticDeadReluCandidates, outputs, zeroOutInputs, inputs);
        } else {
            System.out.printf("  -> Topology: Zero-Out Inputs: %d/%d%n",
                    zeroOutInputs, inputs);
        }

        if (nanWeightCount > 0 || infWeightCount > 0 || nanBiasCount > 0 || infBiasCount > 0) {
            System.out.printf("  [WARNING] Non-finite values detected -> Weights (NaN=%d, Inf=%d), Biases (NaN=%d, Inf=%d)%n",
                    nanWeightCount, infWeightCount, nanBiasCount, infBiasCount);
        }
        if (staticDeadReluCandidates > 0 || zeroOutInputs > 0) {
            System.out.printf("  [INFO] Flagged %d static dead-ReLU candidate output(s) and %d near-zero input fan-out(s) (threshold=%.0e)%n",
                    staticDeadReluCandidates, zeroOutInputs, ZERO_EPS);
        }
        System.out.println();
    }
}
