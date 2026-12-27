FROM local/developer-jdk25:minimal
LABEL maintainer="daveray@daveray.net"
LABEL description="ubi10/minimal with Jdk-25, maven 3.10, and developer tools - base image"

# Switch to non-root development user context
WORKDIR /app
ENV HOME=/home/developer
USER developer

#RUN mvn clean install
# open interactive bash as default
ENTRYPOINT ["/usr/bin/bash"]
