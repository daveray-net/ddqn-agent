package net.daveray.ddqn.util;

import java.io.*;
import java.nio.*;
import java.nio.channels.FileChannel;
import java.nio.file.*;
import java.util.*;
import jdk.incubator.vector.*;
import net.daveray.ddqn.agent.DDQNAgent;
import net.daveray.ddqn.net.NetworkArchitecture;
import net.daveray.ddqn.net.RainbowIQNNetwork;


/**
 *
 * Drop-In Offline Exporter Utility (InferenceWeightExporter.java)
 *
 * Reads your existing RAINBOW_IQN (or NOISY_DUELING)
 * checkpoint, transposes every weight matrix to [outputs][paddedInputs], pads rows
 * to DoubleVector.SPECIES_PREFERRED.length() so you never need scalar tail loops,
 * and writes a clean inference-only binary file:
 *
**/

public final class InferenceWeightExporter {
    public static final int INFERENCE_MAGIC = 0x49514E56; // "IQNV"
    private static final int LANES = DoubleVector.SPECIES_PREFERRED.length();

    public record LayerBlock(String name, int inputs, int outputs, int paddedInputs,
                             boolean relu, double[] transposedWeights, double[] biases) {}

    public static void main(String[] args) throws IOException {
        Path inPath = Path.of(args.length > 0 ? args[0] : NetworkArchitecture.RAINBOW_IQN.defaultWeightsPath());
        Path outPath = Path.of(args.length > 1 ? args[1] : inPath.toString().replace(".bin", "-vec.bin"));
        int hiddenDim = args.length > 2 ? Integer.parseInt(args[2]) : 64;
        int actionDim = args.length > 3 ? Integer.parseInt(args[3]) : 3;

        exportForVectorApi(inPath, outPath, hiddenDim, actionDim);
        System.out.println("Exported SIMD-aligned inference weights to: " + outPath);
    }

    public static void exportForVectorApi(Path checkpointFile, Path outputFile,
                                          int hiddenDim, int actionDim) throws IOException {
        long fileSize = Files.size(checkpointFile);
        List<LayerBlock> layers = new ArrayList<>();

        try (DataInputStream dis = new DataInputStream(new BufferedInputStream(Files.newInputStream(checkpointFile)))) {
            int firstInt = dis.readInt();
            if (firstInt != DDQNAgent.CHECKPOINT_MAGIC) {
                throw new IOException("Expected versioned DDQN checkpoint magic.");
            }
            NetworkArchitecture arch = NetworkArchitecture.fromTypeId(dis.readInt());
            int globalStep = dis.readInt();

            // Reuse your existing stateDim inference logic (or pass explicitly)
            int streamDim = Math.max(16, hiddenDim / 2);
            int stateDim = inferRainbowStateDim(fileSize, arch, hiddenDim, streamDim, actionDim);

            if (arch == NetworkArchitecture.RAINBOW_IQN) {
                layers.add(readDenseTransposed(dis, "sharedFc1", stateDim, hiddenDim, true));
                layers.add(readDenseTransposed(dis, "cosineEmbed", RainbowIQNNetwork.COSINE_EMBEDDING_DIM, hiddenDim, true));
                layers.add(readNoisyMeanTransposed(dis, "valueFc", hiddenDim, streamDim, true));
                layers.add(readNoisyMeanTransposed(dis, "valueOut", streamDim, 1, false));
                layers.add(readNoisyMeanTransposed(dis, "advFc", hiddenDim, streamDim, true));
                layers.add(readNoisyMeanTransposed(dis, "advOut", streamDim, actionDim, false));
            } else {
                throw new UnsupportedOperationException("Add branch for arch: " + arch);
            }

            writeVectorBundle(outputFile, arch.typeId(), globalStep, stateDim, hiddenDim, actionDim, layers);
        }
    }

    private static LayerBlock readDenseTransposed(DataInputStream dis, String name,
                                                  int inputs, int outputs, boolean relu) throws IOException {
        int paddedInputs = padToLanes(inputs);
        double[] transposed = new double[outputs * paddedInputs];

        // Checkpoint stores [inputs][outputs]; transpose to [outputs][paddedInputs]
        for (int i = 0; i < inputs; i++) {
            for (int j = 0; j < outputs; j++) {
                double w = dis.readDouble();
                dis.readDouble(); // skip mWeights
                dis.readDouble(); // skip vWeights
                transposed[j * paddedInputs + i] = w;
            }
        }
        double[] biases = new double[outputs];
        for (int j = 0; j < outputs; j++) {
            biases[j] = dis.readDouble();
            dis.readDouble(); // skip mBias
            dis.readDouble(); // skip vBias
        }
        return new LayerBlock(name, inputs, outputs, paddedInputs, relu, transposed, biases);
    }

    private static LayerBlock readNoisyMeanTransposed(DataInputStream dis, String name,
                                                      int inputs, int outputs, boolean relu) throws IOException {
        int paddedInputs = padToLanes(inputs);
        double[] transposed = new double[outputs * paddedInputs];

        // Checkpoint stores 6 doubles per param; keep only deterministic muW for eval/live inference
        for (int i = 0; i < inputs; i++) {
            for (int j = 0; j < outputs; j++) {
                double muW = dis.readDouble();
                for (int k = 0; k < 5; k++) dis.readDouble(); // skip mMu, vMu, sig, mSig, vSig
                transposed[j * paddedInputs + i] = muW;
            }
        }
        double[] biases = new double[outputs];
        for (int j = 0; j < outputs; j++) {
            biases[j] = dis.readDouble(); // muB
            for (int k = 0; k < 5; k++) dis.readDouble(); // skip mMu, vMu, sig, mSig, vSig
        }
        return new LayerBlock(name, inputs, outputs, paddedInputs, relu, transposed, biases);
    }

    private static void writeVectorBundle(Path outFile, int archId, int globalStep,
                                          int stateDim, int hiddenDim, int actionDim,
                                          List<LayerBlock> layers) throws IOException {
        long totalBytes = 28L; // Header: magic, archId, step, stateDim, hiddenDim, actionDim, layerCount
        for (LayerBlock l : layers) {
            totalBytes += 16L + (long) (l.transposedWeights.length + l.biases.length) * Double.BYTES;
        }

        ByteBuffer buf = ByteBuffer.allocateDirect((int) totalBytes).order(ByteOrder.nativeOrder());
        buf.putInt(INFERENCE_MAGIC);
        buf.putInt(archId);
        buf.putInt(globalStep);
        buf.putInt(stateDim);
        buf.putInt(hiddenDim);
        buf.putInt(actionDim);
        buf.putInt(layers.size());

        for (LayerBlock l : layers) {
            buf.putInt(l.inputs);
            buf.putInt(l.outputs);
            buf.putInt(l.paddedInputs);
            buf.putInt(l.relu ? 1 : 0);
            buf.asDoubleBuffer().put(l.transposedWeights);
            buf.position(buf.position() + l.transposedWeights.length * Double.BYTES);
            buf.asDoubleBuffer().put(l.biases);
            buf.position(buf.position() + l.biases.length * Double.BYTES);
        }

        buf.flip();
        try (FileChannel ch = FileChannel.open(outFile,
                StandardOpenOption.CREATE, StandardOpenOption.WRITE, StandardOpenOption.TRUNCATE_EXISTING)) {
            while (buf.hasRemaining()) ch.write(buf);
        }
    }

    private static int padToLanes(int dim) {
        return ((dim + LANES - 1) / LANES) * LANES;
    }

    private static int inferRainbowStateDim(long fileSize, NetworkArchitecture arch,
                                            int hiddenDim, int streamDim, int actionDim) {
        long fixedBytes = 24L * ((long) RainbowIQNNetwork.COSINE_EMBEDDING_DIM * hiddenDim + hiddenDim)
                + 48L * ((long) hiddenDim * streamDim + streamDim) * 2
                + 48L * ((long) streamDim * 1 + 1)
                + 48L * ((long) streamDim * actionDim + actionDim);
        long perInputBytes = 24L * hiddenDim;
        for (long epsBytes : new long[]{16L, 0L}) {
            long firstLayerBytes = fileSize - 12L - fixedBytes - epsBytes - (24L * hiddenDim);
            if (firstLayerBytes > 0 && firstLayerBytes % perInputBytes == 0) {
                return (int) (firstLayerBytes / perInputBytes);
            }
        }
        throw new IllegalArgumentException("Cannot infer stateDim for file size: " + fileSize);
    }
}
