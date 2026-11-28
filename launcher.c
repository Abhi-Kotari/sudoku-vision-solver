#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <signal.h>

int find_free_port() {
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock < 0) return 58391;
    struct sockaddr_in serv_addr;
    memset(&serv_addr, 0, sizeof(serv_addr));
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_addr.s_addr = inet_addr("127.0.0.1");
    serv_addr.sin_port = 0; // Kernel dynamically assigns a free port
    if (bind(sock, (struct sockaddr *)&serv_addr, sizeof(serv_addr)) < 0) {
        close(sock);
        return 58392;
    }
    socklen_t len = sizeof(serv_addr);
    getsockname(sock, (struct sockaddr *)&serv_addr, &len);
    int port = ntohs(serv_addr.sin_port);
    close(sock);
    return port;
}

int main(int argc, char *argv[]) {
    int port = find_free_port();
    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);
    setenv("PORT", port_str, 1);

    // Launch python server in background
    pid_t pid = fork();
    if (pid == 0) {
        // Child: run python backend
        chdir("/Users/akotari/sudoku-vision-solver");
        char *python_args[] = {
            "/Users/akotari/sudoku-solver-env/bin/python3",
            "/Users/akotari/sudoku-vision-solver/app.py",
            NULL
        };
        execv(python_args[0], python_args);
        _exit(1);
    }

    // Wait a brief moment for Flask to initialize
    usleep(700000); // 700ms

    char url[64];
    snprintf(url, sizeof(url), "http://127.0.0.1:%d", port);

    // Check if Chrome is installed for dedicated standalone app window (0 browser tabs)
    if (access("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", X_OK) == 0) {
        char app_arg[128];
        snprintf(app_arg, sizeof(app_arg), "--app=%s", url);
        char *chrome_args[] = {
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            app_arg,
            "--user-data-dir=/tmp/sudoku_standalone_app_profile",
            "--window-size=1220,840",
            NULL
        };
        execv(chrome_args[0], chrome_args);
    } else {
        // Fallback to default browser
        char *open_args[] = {
            "/usr/bin/open",
            url,
            NULL
        };
        execv(open_args[0], open_args);
    }

    return 0;
}
