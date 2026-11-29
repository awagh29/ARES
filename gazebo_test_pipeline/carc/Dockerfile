FROM ros:jazzy-ros-base-noble
COPY install_runtime.sh /usr/local/bin/ares-install-runtime
COPY container_entrypoint.sh /usr/local/bin/ares-gazebo-env
RUN bash /usr/local/bin/ares-install-runtime && chmod 755 /usr/local/bin/ares-gazebo-env
ENTRYPOINT ["/usr/local/bin/ares-gazebo-env"]
CMD ["bash"]
