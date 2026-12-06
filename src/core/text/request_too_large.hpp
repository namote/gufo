#ifndef GUFO_SERVER_REQUEST_TOO_LARGE_HPP_
#define GUFO_SERVER_REQUEST_TOO_LARGE_HPP_

#include <stdexcept>

namespace gufo::server {

/// The client's request does not fit: its prompt the model's context, or its
/// image the memory the server can free. The one length_error a reply
/// reports as the client's (400 context_length_exceeded) when it surfaces
/// from a generation's Wait; a plain std::length_error from Wait comes from
/// the engine after admission and is an internal error.
class RequestTooLarge : public std::length_error {
public:
  using std::length_error::length_error;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_REQUEST_TOO_LARGE_HPP_
