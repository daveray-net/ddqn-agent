package net.daveray.ddqn.util;

import java.util.List;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;

@JsonIgnoreProperties(ignoreUnknown = true)
public record Result(
    List<Long> timestamp,
    Indicators indicators
) {}