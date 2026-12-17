#include "app/app.hpp"

int main(int argc, char** argv) {
    return tv::runApp(tv::parseOptions(argc, argv));
}
