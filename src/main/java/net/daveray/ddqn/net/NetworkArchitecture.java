package net.daveray.ddqn.net;

public enum NetworkArchitecture {
    SINGLE(1, "data/nq_ddqn_weights.bin", "data/nq_ddqn_weights_best.bin", false, false),
    DUELING(2, "data/nq_dueling_weights.bin", "data/nq_dueling_weights_best.bin", false, false),
    NOISY_DUELING(3, "data/nq_noisy_dueling_weights.bin", "data/nq_noisy_dueling_weights_best.bin", true, false),
    RAINBOW_IQN(4, "data/nq_rainbow_iqn_weights.bin", "data/nq_rainbow_iqn_weights_best.bin", true, true);

    private final int typeId;
    private final String defaultWeightsPath;
    private final String defaultBestWeightsPath;
    private final boolean noisyNets;
    private final boolean distributional;

    NetworkArchitecture(int typeId, String defaultWeightsPath, String defaultBestWeightsPath,
                        boolean noisyNets, boolean distributional) {
        this.typeId = typeId;
        this.defaultWeightsPath = defaultWeightsPath;
        this.defaultBestWeightsPath = defaultBestWeightsPath;
        this.noisyNets = noisyNets;
        this.distributional = distributional;
    }

    public int typeId() {
        return typeId;
    }

    public String defaultWeightsPath() {
        return defaultWeightsPath;
    }

    public String defaultBestWeightsPath() {
        return defaultBestWeightsPath;
    }

    public boolean usesNoisyNets() {
        return noisyNets;
    }

    public boolean isDistributional() {
        return distributional;
    }

    public static NetworkArchitecture fromString(String raw) {
        if (raw == null || raw.isBlank()) {
            return SINGLE;
        }
        return switch (raw.trim().toLowerCase()) {
            case "rainbow_iqn", "rainbow-iqn", "rainbowiqn", "rainbow", "iqn" -> RAINBOW_IQN;
            case "noisy_dueling", "noisy-dueling", "noisydueling", "noisy" -> NOISY_DUELING;
            case "dueling", "duel" -> DUELING;
            case "single", "mlp", "dqn" -> SINGLE;
            default -> throw new IllegalArgumentException(
                    "Unknown network architecture '" + raw + "'. Valid options: single, dueling, noisy_dueling, rainbow_iqn");
        };
    }

    public static NetworkArchitecture fromTypeId(int id) {
        for (NetworkArchitecture arch : values()) {
            if (arch.typeId == id) {
                return arch;
            }
        }
        throw new IllegalArgumentException("Unknown checkpoint architecture typeId: " + id);
    }
}
