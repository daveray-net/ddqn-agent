FROM registry.access.redhat.com/ubi10/ubi-minimal:latest
#FROM registry.access.redhat.com/ubi10/openjdk-25
LABEL maintainer="daveray@daveray.net"
LABEL description="Jdk-25 with maven 3.10 base image and deveoper tools"
ENV SMDEV_CONTAINER_OFF=1
WORKDIR /tmp
USER root
RUN microdnf update --setopt install_weak_deps=0 -y \
    && microdnf install --setopt install_weak_deps=0 -y \
    java-25-openjdk-devel \
    shadow-utils \
    bash \
    tar \
    gzip \
    zstd \
    ncurses \
    vim \
    jq \
    findutils \
    which \
    procps-ng \
    iproute \
    less \
    && microdnf clean all \
    && curl -LO https://dlcdn.apache.org/maven/maven-3/3.10.3/binaries/apache-maven-3.10.3-bin.tar.gz \
    && tar -xvf apache-maven-3.10.3-bin.tar.gz -C /usr/share \
    && ln -sf /usr/share/apache-maven-3.10.3/bin/mvn /usr/bin/mvn \
    && rm -f apache-maven-3.10.3-bin.tar.gz \
    && rpm -ivh https://mirror.stream.centos.org/9-stream/BaseOS/aarch64/os/Packages/tree-1.8.0-10.el9.aarch64.rpm \
    && rm -rf /var/cache/yum /var/cache/dnf /var/lib/rpm/__db* \
    && find /var/log -type f -delete \
    && useradd -m -u 1000 -d /home/developer -s /usr/bin/bash developer

# Switch to non-root development user context
WORKDIR /app
ENV HOME=/home/developer
USER developer

#RUN mvn clean install
#EXPOSE 8181
# open interactive bash as default
ENTRYPOINT ["/usr/bin/bash"]
