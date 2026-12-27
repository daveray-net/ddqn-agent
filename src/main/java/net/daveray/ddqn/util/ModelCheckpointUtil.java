package net.daveray.ddqn.util;

import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import net.daveray.ddqn.agent.DDQNAgent;

/**
 * Lightweight checkpointing utility that isolates filesystem directory/existence checks
 * from training and evaluation harnesses.
 */
public final class ModelCheckpointUtil {

    // Suppress instantiation
    private ModelCheckpointUtil() {}

    /**
     * Returns true if a non-empty checkpoint file exists at the given path.
     */
    public static boolean checkpointExists(String filePath) {
        if (filePath == null || filePath.isBlank()) {
            return false;
        }
        File file = new File(filePath);
        return file.exists() && file.isFile() && file.length() > 0;
    }

    /**
     * Ensures parent directories exist and delegates binary serialization to DDQNAgent.
     */
    public static void saveWeightsSafely(DDQNAgent agent, String filePath) {
        if (agent == null || filePath == null || filePath.isBlank()) {
            System.err.println("[ERROR] Checkpoint parameter invalid. Aborting save.");
            return;
        }

        File targetFile = new File(filePath);
        
        // Explicitly inspect and establish directory boundaries to block silent IO drops
        if (targetFile.getParentFile() != null && !targetFile.getParentFile().exists()) {
            targetFile.getParentFile().mkdirs();
        }

        agent.saveWeights(filePath);
    }
}
