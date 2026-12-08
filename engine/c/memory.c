#include "ns_memory.h"
#include <stdlib.h>
#include <string.h>
void *ns_alloc(size_t bytes) {
    return malloc(bytes == 0 ? 1 : bytes);
}
void ns_free(void *ptr) {
    free(ptr);
}
char *ns_strdup(const char *text) {
    if (text == NULL) return NULL;
    size_t length = strlen(text) + 1;
    char *copy = (char *)ns_alloc(length);
    if (copy != NULL) memcpy(copy, text, length);
    return copy;
}
