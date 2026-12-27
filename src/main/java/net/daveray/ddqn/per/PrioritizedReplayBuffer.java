package net.daveray.ddqn.per;

import java.util.Random;

public class PrioritizedReplayBuffer {
    
    // Decoupled transition container inside the buffer
    public static class Transition {
        public final double[] state;
        public final int action;
        public final double reward;
        public final double[] nextState;
        public final boolean done;
        public final int actualSteps;

        public Transition(double[] state, int action, double reward, double[] nextState, boolean done) {
            this(state, action, reward, nextState, done, 1);
        }

        public Transition(double[] state, int action, double reward, double[] nextState, boolean done, int actualSteps) {
            this.state = state;
            this.action = action;
            this.reward = reward;
            this.nextState = nextState;
            this.done = done;
            this.actualSteps = Math.max(1, actualSteps);
        }
    }

    // Mini-batch container passing samples along with weights and internal indexes
    public static class BatchSamples {
        public final Transition[] transitions;
        public final int[] indices;
        public final double[] weights;

        public BatchSamples(int size) {
            this.transitions = new Transition[size];
            this.indices = new int[size];
            this.weights = new double[size];
        }
    }

    private final int capacity;
    private final Transition[] data;
    private final double[] sumTree;
    private final double[] minTree;
    private final int leafOffset; // Explicitly tracks where parent nodes end and leaf nodes begin
    
    private int writePtr = 0;
    private int currentSize = 0;
    
    // Hyperparameters for priority shaping
    private final double alpha = 0.6;  // Controls how much prioritization is used (0 = uniform, 1 = full PER)
    private double beta = 0.4;         // Corrects Importance Sampling (IS) bias; anneals up to 1.0
    private final double betaIncrement = 0.001;
    private double maxPriority = 1.0;  // Initial priority given to new experiences

    public PrioritizedReplayBuffer(int capacity) {
        this.capacity = capacity;
        this.data = new Transition[capacity];
        
        // 1. Calculate the exact power of two boundary
        int pow2 = getNextPowerOfTwo(capacity);
        // 2. Leaf nodes begin exactly after the (pow2 - 1) internal nodes
        this.leafOffset = pow2 - 1;
        
        // A complete binary tree of capacity leaves requires 2 * capacity - 1 nodes.
        // We look for the next power of two to safely bound a flat array structure.
        // 3. Size the flat array structure cleanly
        int treeSize = 2 * leafOffset + 1;
        this.sumTree = new double[treeSize];
        this.minTree = new double[treeSize];
        java.util.Arrays.fill(minTree, Double.MAX_VALUE);
    }

    private int getNextPowerOfTwo(int n) {
        int target = 1;
        while (target < n) target <<= 1;
        return target;
    }

    public int getSize() {
        return currentSize;
    }

    /**
     * Resets the circular buffer and sum/min priority trees to an empty state.
     */
    public void clear() {
        java.util.Arrays.fill(data, null);
        java.util.Arrays.fill(sumTree, 0.0);
        java.util.Arrays.fill(minTree, Double.MAX_VALUE);
        writePtr = 0;
        currentSize = 0;
        maxPriority = 1.0;
    }

    /**
     * Pushes a transition into the circular array and updates the trees with maxPriority.
     */
    public void add(double[] state, int action, double reward, double[] nextState, boolean done) {
        add(state, action, reward, nextState, done, 1);
    }

    public void add(double[] state, int action, double reward, double[] nextState, boolean done, int actualSteps) {
        Transition t = new Transition(state, action, reward, nextState, done, actualSteps);
        data[writePtr] = t;
        
        // New items enter with maxPriority to guarantee they are seen at least once
        int treeIdx = writePtr + leafOffset;
        updateTree(treeIdx, Math.pow(maxPriority, alpha));

        writePtr = (writePtr + 1) % capacity;
        if (currentSize < capacity) {
            currentSize++;
        }
    }

    /**
     * Samples a batch proportional to their Temporal Difference (TD) error priority.
     */
    public BatchSamples sample(int batchSize, Random rand) {
        BatchSamples batch = new BatchSamples(batchSize);
        double totalPriority = sumTree[0]; // Root node contains total priority sum
        double segment = totalPriority / batchSize;
        
        double maxWeight = 0.0;
        
        // Internal trees tracking min priority values for weight normalization
        double minP = minTree[0] / totalPriority;
        if (minP == 0) minP = 1e-6;

        for (int i = 0; i < batchSize; i++) {
            double bound = segment * i + rand.nextDouble() * segment;
            int treeIdx = retrieveLeafIndex(0, bound);
            int dataIdx = treeIdx - leafOffset;
            
            // Bounds check for initialization edges
            if (dataIdx >= capacity || data[dataIdx] == null) {
                dataIdx = rand.nextInt(currentSize);
                treeIdx = dataIdx + leafOffset;
            }
            
            batch.transitions[i] = data[dataIdx];
            batch.indices[i] = treeIdx;
            
            double priority = sumTree[treeIdx];
            double probability = priority / totalPriority;
            
            // Importance Sampling weight computation: (1 / (N * P_i)) ^ beta
            batch.weights[i] = Math.pow(currentSize * probability, -beta);
            if (batch.weights[i] > maxWeight) {
                maxWeight = batch.weights[i];
            }
        }
        
        // Normalize IS weights against maximum weight to keep scale bounded inside [0, 1]
        for (int i = 0; i < batchSize; i++) {
            batch.weights[i] /= (maxWeight == 0 ? 1.0 : maxWeight);
        }
        
        // Anneal beta parameter towards 1.0
        beta = Math.min(1.0, beta + betaIncrement);
        return batch;
    }

    /**
     * Updates target tree weights across the tree structure given new absolute TD values.
     */
    public void updatePriorities(int[] treeIndices, double[] tdErrors) {
        for (int i = 0; i < treeIndices.length; i++) {
            double absTd = Math.abs(tdErrors[i]) + 1e-5; // Add epsilon to avoid zero selection
            if (absTd > maxPriority) {
                maxPriority = absTd;
            }
            double priorityPower = Math.pow(absTd, alpha);
            updateTree(treeIndices[i], priorityPower);
        }
    }

    private void updateTree(int treeIdx, double value) {
        sumTree[treeIdx] = value;
        minTree[treeIdx] = value;
        
        // Propagate updates up to the root
        while (treeIdx > 0) {
            treeIdx = (treeIdx - 1) / 2;
            int left = 2 * treeIdx + 1;
            int right = 2 * treeIdx + 2;
            
            sumTree[treeIdx] = sumTree[left] + (right < sumTree.length ? sumTree[right] : 0.0);
            minTree[treeIdx] = Math.min(minTree[left], right < minTree.length ? minTree[right] : Double.MAX_VALUE);
        }
    }

    private int retrieveLeafIndex(int treeIdx, double value) {
        int left = 2 * treeIdx + 1;
        int right = left + 1;
        
        if (left >= sumTree.length) {
            return treeIdx; // Arrived at leaf node
        }
        
        if (value <= sumTree[left]) {
            return retrieveLeafIndex(left, value);
        } else {
            return retrieveLeafIndex(right, value - sumTree[left]);
        }
    }
}
